import os
from pathlib import Path

import yaml

from dryads.registry import Registry
from tests.conftest import make_manifest_dict, write_toy_model_dir


def test_scan_registers_valid_and_refuses_invalid(toy_models_dir: Path) -> None:
    broken = toy_models_dir / "broken"
    broken.mkdir()
    (broken / "model.yaml").write_text(yaml.safe_dump(make_manifest_dict(id="broken", task="fly")))

    registry = Registry(toy_models_dir)
    registry.scan()

    assert [m.manifest.id for m in registry.models()] == ["toy-detect"]
    assert len(registry.errors()) == 1
    assert "task" in registry.errors()[0].reason


def test_missing_weights_refused(toy_models_dir: Path) -> None:
    (toy_models_dir / "toy-detect" / "model.onnx").unlink()
    registry = Registry(toy_models_dir)
    registry.scan()
    assert registry.models() == []
    assert "model.onnx" in registry.errors()[0].reason


def test_duplicate_id_refused(toy_models_dir: Path) -> None:
    duplicate = toy_models_dir / "zz-duplicate"
    duplicate.mkdir()
    (duplicate / "model.yaml").write_text(yaml.safe_dump(make_manifest_dict()))
    (duplicate / "model.onnx").write_bytes(b"not really onnx, existence is enough here")

    registry = Registry(toy_models_dir)
    registry.scan()
    assert len(registry.models()) == 1
    assert "duplicate" in registry.errors()[0].reason


def test_hot_reload_on_new_model_dir(toy_models_dir: Path) -> None:
    registry = Registry(toy_models_dir)
    registry.scan()
    assert registry.refresh_if_changed() is False

    write_toy_model_dir(toy_models_dir, id="toy-second")
    assert registry.refresh_if_changed() is True
    assert sorted(m.manifest.id for m in registry.models()) == ["toy-detect", "toy-second"]


def test_hot_reload_on_manifest_edit(toy_models_dir: Path) -> None:
    registry = Registry(toy_models_dir)
    registry.scan()

    manifest_path = toy_models_dir / "toy-detect" / "model.yaml"
    manifest_path.write_text(yaml.safe_dump(make_manifest_dict(name="Renamed")))
    stat = manifest_path.stat()
    os.utime(manifest_path, (stat.st_atime, stat.st_mtime + 5))

    assert registry.refresh_if_changed() is True
    assert registry.models()[0].manifest.name == "Renamed"


def test_missing_models_dir_is_empty_not_fatal(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "nowhere")
    registry.scan()
    assert registry.models() == []


def test_hot_reload_when_weights_arrive_after_manifest(toy_models_dir: Path) -> None:
    # Copying a model directory usually lands model.yaml before the weights.
    weights = toy_models_dir / "toy-detect" / "model.onnx"
    payload = weights.read_bytes()
    weights.unlink()
    registry = Registry(toy_models_dir)
    registry.scan()
    assert registry.models() == []

    weights.write_bytes(payload)
    assert registry.refresh_if_changed() is True
    assert [m.manifest.id for m in registry.models()] == ["toy-detect"]
