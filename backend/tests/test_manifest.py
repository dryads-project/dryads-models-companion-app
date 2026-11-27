from pathlib import Path

import pytest
import yaml

from dryads.registry import Manifest, ManifestError, load_manifest
from tests.conftest import make_manifest_dict


def test_valid_detect_manifest_parses() -> None:
    manifest = Manifest.model_validate(make_manifest_dict())
    assert manifest.id == "toy-detect"
    assert manifest.classes == {0: "smoke", 1: "fire"}
    assert manifest.output is not None
    assert manifest.output.nms.iou == 0.45
    assert manifest.input is not None
    assert manifest.input.letterbox is True


def test_simulate_manifest_swaps_blocks() -> None:
    data = make_manifest_dict(
        id="toy-sim",
        task="simulate",
        modality="geospatial",
        runtime={"format": "torch_pickle", "file": "model.pt"},
        simulation={"kind": "hybrid_increment_transformer"},
    )
    del data["input"], data["output"], data["classes"]
    manifest = Manifest.model_validate(data)
    assert manifest.simulation is not None
    assert manifest.input is None


def test_detect_requires_classes() -> None:
    data = make_manifest_dict()
    del data["classes"]
    with pytest.raises(ValueError, match="classes"):
        Manifest.model_validate(data)


def test_simulate_rejects_detection_blocks() -> None:
    data = make_manifest_dict(
        task="simulate", simulation={"kind": "hybrid_increment_transformer"}
    )
    with pytest.raises(ValueError, match="simulate"):
        Manifest.model_validate(data)


def test_bad_id_slug_rejected() -> None:
    with pytest.raises(ValueError, match="id"):
        Manifest.model_validate(make_manifest_dict(id="Not A Slug"))


def test_unknown_field_rejected() -> None:
    with pytest.raises(ValueError, match="surprise"):
        Manifest.model_validate(make_manifest_dict(surprise=True))


def test_load_manifest_reports_precise_reason(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(make_manifest_dict(task="fly")))
    with pytest.raises(ManifestError, match="task"):
        load_manifest(path)


def test_load_manifest_rejects_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "model.yaml"
    path.write_text("- just\n- a\n- list\n")
    with pytest.raises(ManifestError, match="mapping"):
        load_manifest(path)


def test_license_is_optional() -> None:
    data = make_manifest_dict()
    del data["license"]
    assert Manifest.model_validate(data).license is None
