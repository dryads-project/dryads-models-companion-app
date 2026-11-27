"""End-to-end: a real ONNX model (generated in conftest) through registry,
session, preprocessing, decoding, coordinate mapping, CLI, and the models API.

The toy model always emits one box in model-input space:
cx 320, cy 320, w 100, h 50, class 0 (smoke) at 0.9 -> xyxy [270, 295, 370, 345].
"""

import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from dryads.api.app import create_app
from dryads.cli import app as cli_app
from dryads.registry import Registry
from dryads.runners.vision.infer import VisionRunner


def write_image(path: Path, width: int, height: int) -> Path:
    cv2.imwrite(str(path), np.full((height, width, 3), 90, dtype=np.uint8))
    return path


@pytest.fixture
def runner(toy_models_dir: Path) -> VisionRunner:
    registry = Registry(toy_models_dir)
    registry.scan()
    model = registry.get("toy-detect")
    assert model is not None
    return VisionRunner(model)


class TestVisionRunner:
    def test_square_image_identity_mapping(self, runner: VisionRunner, tmp_path: Path) -> None:
        detections = runner.infer_path(write_image(tmp_path / "img.png", 640, 640))
        assert len(detections) == 1
        d = detections[0]
        assert d.class_name == "smoke"
        assert d.confidence == pytest.approx(0.9, abs=1e-5)
        assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((270, 295, 370, 345), abs=0.5)

    def test_letterboxed_image_maps_back(self, runner: VisionRunner, tmp_path: Path) -> None:
        # 1280x720 -> gain 0.5, pad_y 140. Box maps to [540, 310, 740, 410].
        detections = runner.infer_path(write_image(tmp_path / "img.png", 1280, 720))
        assert len(detections) == 1
        d = detections[0]
        assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((540, 310, 740, 410), abs=1.0)

    def test_unreadable_image_raises(self, runner: VisionRunner, tmp_path: Path) -> None:
        bad = tmp_path / "not-an-image.png"
        bad.write_bytes(b"junk")
        with pytest.raises(ValueError, match="cannot read image"):
            runner.infer_path(bad)


class TestCli:
    def test_infer_json(self, registry_env: Path, tmp_path: Path) -> None:
        image = write_image(tmp_path / "img.png", 640, 640)
        args = ["infer", "--model", "toy-detect", "--input", str(image), "--json"]
        result = CliRunner().invoke(cli_app, args)
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output.strip())
        assert payload["detections"][0]["class_name"] == "smoke"
        assert payload["detections"][0]["confidence"] == pytest.approx(0.9, abs=1e-5)

    def test_infer_human_readable(self, registry_env: Path, tmp_path: Path) -> None:
        image = write_image(tmp_path / "img.png", 640, 640)
        args = ["infer", "--model", "toy-detect", "--input", str(image)]
        result = CliRunner().invoke(cli_app, args)
        assert result.exit_code == 0, result.output
        assert "1 detection(s)" in result.output
        assert "smoke" in result.output

    def test_unknown_model_lists_registered(self, registry_env: Path, tmp_path: Path) -> None:
        image = write_image(tmp_path / "img.png", 64, 64)
        result = CliRunner().invoke(cli_app, ["infer", "--model", "nope", "--input", str(image)])
        assert result.exit_code == 1
        assert "toy-detect" in result.output


class TestModelsApi:
    async def test_list_get_reload(self, registry_env: Path) -> None:
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            listed = await client.get("/api/models")
            assert listed.status_code == 200
            assert [m["id"] for m in listed.json()] == ["toy-detect"]

            card = await client.get("/api/models/toy-detect")
            assert card.status_code == 200
            assert card.json()["classes"] == {"0": "smoke", "1": "fire"}

            missing = await client.get("/api/models/ghost")
            assert missing.status_code == 404

            reloaded = await client.post("/api/models/reload")
            assert reloaded.status_code == 200
            assert reloaded.json()["models"] == ["toy-detect"]
            assert reloaded.json()["errors"] == []
