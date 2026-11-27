import asyncio
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from dryads.core.config import get_settings
from dryads.core.db import reset_engine
from dryads.registry import reset_registry

TEST_DB_NAME = "dryads_test"

TOY_NC = 2
TOY_ANCHORS = 8400
# Detection baked into the toy model at anchor 0: cx, cy, w, h, score smoke, score fire.
TOY_DETECTION = (320.0, 320.0, 100.0, 50.0, 0.9, 0.1)
# Second detection (anchor 5) below the manifest conf (0.25) but above the job
# floor (0.05) — exercises store-everything / filter-at-query-time.
TOY_LOW_CONF_DETECTION = (100.0, 100.0, 40.0, 40.0, 0.02, 0.12)


def make_manifest_dict(**overrides: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "id": "toy-detect",
        "name": "Toy detector",
        "version": "1.0.0",
        "description": "Constant-output ONNX model for end-to-end tests.",
        "task": "detect",
        "modality": "image",
        "runtime": {
            "format": "onnx",
            "file": "model.onnx",
            "providers": ["CPUExecutionProvider"],
        },
        "input": {
            "width": 640,
            "height": 640,
            "layout": "NCHW",
            "color": "RGB",
            "letterbox": True,
            "pad_value": 114,
            "scale": 1 / 255,
        },
        "output": {
            "decoder": "yolo_v8",
            "layout": f"1,4+nc,{TOY_ANCHORS}",
            "nms": {"iou": 0.45, "conf": 0.25},
        },
        "classes": {0: "smoke", 1: "fire"},
        "license": "CC-BY-4.0",
    }
    manifest.update(overrides)
    return manifest


def write_toy_onnx(path: Path) -> None:
    """A real ONNX model with constant [1, 4+nc, anchors] output (input is consumed but inert)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    const = np.zeros((1, 4 + TOY_NC, TOY_ANCHORS), dtype=np.float32)
    const[0, :, 0] = TOY_DETECTION
    const[0, :, 5] = TOY_LOW_CONF_DETECTION

    inputs = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
    outputs = helper.make_tensor_value_info(
        "output0", TensorProto.FLOAT, [1, 4 + TOY_NC, TOY_ANCHORS]
    )
    graph = helper.make_graph(
        nodes=[
            helper.make_node("ReduceSum", ["images"], ["sum"], keepdims=0),
            helper.make_node("Mul", ["sum", "zero"], ["nil"]),
            helper.make_node("Add", ["base", "nil"], ["output0"]),
        ],
        name="toy",
        inputs=[inputs],
        outputs=[outputs],
        initializer=[
            numpy_helper.from_array(np.zeros((), dtype=np.float32), "zero"),
            numpy_helper.from_array(const, "base"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def write_toy_model_dir(models_dir: Path, **manifest_overrides: Any) -> Path:
    manifest = make_manifest_dict(**manifest_overrides)
    model_dir = models_dir / manifest["id"]
    model_dir.mkdir(parents=True)
    (model_dir / "model.yaml").write_text(yaml.safe_dump(manifest))
    write_toy_onnx(model_dir / "model.onnx")
    return model_dir


@pytest.fixture
def toy_models_dir(tmp_path: Path) -> Path:
    models_dir = tmp_path / "models"
    write_toy_model_dir(models_dir)
    return models_dir


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def write_sim_model_dir(models_dir: Path) -> Path:
    """Simulation plugin with a random-weight checkpoint matching the real architecture."""
    import shutil

    model_dir = models_dir / "sim-hybrid"
    model_dir.mkdir(parents=True)
    for sidecar in ("run_metadata.json", "preprocess_spec.json"):
        shutil.copy(FIXTURES_DIR / sidecar, model_dir / sidecar)

    manifest = {
        "id": "sim-hybrid",
        "name": "Hybrid fire evolution (test weights)",
        "version": "0.0.1",
        "task": "simulate",
        "modality": "geospatial",
        "runtime": {"format": "torch_pickle", "file": "best.pt"},
        "simulation": {"kind": "hybrid_increment_transformer"},
        "license": "CC-BY-4.0",
    }
    (model_dir / "model.yaml").write_text(yaml.safe_dump(manifest))

    import json

    import torch
    from inference import build_model_from_run_metadata

    import dryads.runners.simulation.vendor  # noqa: F401

    run_metadata = json.loads((FIXTURES_DIR / "run_metadata.json").read_text())
    torch.manual_seed(7)
    model = build_model_from_run_metadata(run_metadata, torch.device("cpu"))
    torch.save(model.state_dict(), model_dir / "best.pt")
    return model_dir


@pytest.fixture
def sim_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Simulation plugin + toy detect model + demo rasters, wired into settings."""
    from dryads.geo.demo import write_demo_rasters

    models_dir = tmp_path / "models"
    write_toy_model_dir(models_dir)
    write_sim_model_dir(models_dir)
    demo_dir = tmp_path / "demo"
    dem, landcover = write_demo_rasters(demo_dir)

    monkeypatch.setenv("DRYADS_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("DRYADS_DEM_PATH", str(dem))
    monkeypatch.setenv("DRYADS_LANDCOVER_PATH", str(landcover))
    get_settings.cache_clear()
    reset_registry()
    yield models_dir
    get_settings.cache_clear()
    reset_registry()


@pytest.fixture(scope="session")
def test_database_url() -> Iterator[str]:
    """Create (once) and migrate a dedicated test database; point settings at it."""
    base_url = get_settings().database_url
    server_url, _, _ = base_url.rpartition("/")
    test_url = f"{server_url}/{TEST_DB_NAME}"

    async def prepare() -> None:
        admin = create_async_engine(base_url, isolation_level="AUTOCOMMIT")
        async with admin.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": TEST_DB_NAME}
            )
            if not exists:
                await conn.execute(text(f'CREATE DATABASE "{TEST_DB_NAME}"'))
        await admin.dispose()

    asyncio.run(prepare())

    previous = os.environ.get("DRYADS_DATABASE_URL")
    os.environ["DRYADS_DATABASE_URL"] = test_url
    get_settings.cache_clear()
    reset_engine()

    from alembic.config import Config

    from alembic import command

    command.upgrade(Config("alembic.ini"), "head")

    yield test_url

    if previous is None:
        os.environ.pop("DRYADS_DATABASE_URL", None)
    else:
        os.environ["DRYADS_DATABASE_URL"] = previous
    get_settings.cache_clear()
    reset_engine()


@pytest.fixture
def db_env(test_database_url: str) -> str:
    return test_database_url


@pytest.fixture
def registry_env(
    toy_models_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Point settings + the global registry at the toy models dir for API/CLI tests."""
    monkeypatch.setenv("DRYADS_MODELS_DIR", str(toy_models_dir))
    get_settings.cache_clear()
    reset_registry()
    yield toy_models_dir
    get_settings.cache_clear()
    reset_registry()
