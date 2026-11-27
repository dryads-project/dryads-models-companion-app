"""Registry of model plugins: one directory per model under settings.models_dir.

The registry rescans automatically when the directory tree changes (checked via
a cheap stat signature on every access), so dropping in a new model directory —
or editing a manifest — takes effect without a restart.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from dryads.core.config import get_settings
from dryads.registry.manifest import MANIFEST_NAME, Manifest, ManifestError, load_manifest

logger = logging.getLogger(__name__)

Signature = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class RegisteredModel:
    manifest: Manifest
    path: Path

    @property
    def weights_path(self) -> Path:
        return self.path / self.manifest.runtime.file


@dataclass(frozen=True)
class ScanError:
    directory: str
    reason: str


class Registry:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._models: dict[str, RegisteredModel] = {}
        self._errors: list[ScanError] = []
        self._signature: Signature | None = None

    def scan(self) -> None:
        """Full rescan. Invalid model directories are refused and recorded, never half-loaded."""
        signature = self._compute_signature()
        models: dict[str, RegisteredModel] = {}
        errors: list[ScanError] = []

        if not self.models_dir.is_dir():
            logger.warning("models directory %s does not exist; registry is empty", self.models_dir)
        else:
            for entry in sorted(p for p in self.models_dir.iterdir() if p.is_dir()):
                manifest_path = entry / MANIFEST_NAME
                if not manifest_path.is_file():
                    errors.append(ScanError(entry.name, f"no {MANIFEST_NAME} in directory"))
                    continue
                try:
                    manifest = load_manifest(manifest_path)
                except ManifestError as exc:
                    errors.append(ScanError(entry.name, str(exc)))
                    continue
                weights = entry / manifest.runtime.file
                if not weights.is_file():
                    errors.append(
                        ScanError(entry.name, f"runtime.file '{manifest.runtime.file}' not found")
                    )
                    continue
                if manifest.simulation is not None:
                    missing = [s for s in manifest.simulation.sidecars if not (entry / s).is_file()]
                    if missing:
                        errors.append(
                            ScanError(entry.name, f"missing simulation sidecars: {missing}")
                        )
                        continue
                if manifest.id in models:
                    errors.append(
                        ScanError(
                            entry.name,
                            f"duplicate model id '{manifest.id}' "
                            f"(already registered from {models[manifest.id].path.name})",
                        )
                    )
                    continue
                models[manifest.id] = RegisteredModel(manifest=manifest, path=entry)

        for error in errors:
            logger.warning("registry: refused %s: %s", error.directory, error.reason)
        logger.info(
            "registry: %d model(s) registered from %s (%d refused)",
            len(models),
            self.models_dir,
            len(errors),
        )
        self._models = models
        self._errors = errors
        self._signature = signature

    def _compute_signature(self) -> Signature:
        if not self.models_dir.is_dir():
            return ()
        entries: list[tuple[str, float]] = []
        for entry in self.models_dir.iterdir():
            if not entry.is_dir():
                continue
            # Every top-level file counts, not just the manifest: weights and
            # sidecars usually finish copying after model.yaml, and a model
            # refused for a missing file must be picked up once it lands.
            try:
                files = [f for f in entry.iterdir() if f.is_file()]
            except OSError:
                files = []
            for file in files:
                try:
                    stat = file.stat()
                except OSError:  # vanished mid-scan
                    continue
                entries.append((f"{entry.name}/{file.name}", stat.st_mtime))
            entries.append((entry.name, -1.0))
        return tuple(sorted(entries))

    def refresh_if_changed(self) -> bool:
        if self._signature != self._compute_signature():
            self.scan()
            return True
        return False

    def models(self) -> list[RegisteredModel]:
        return list(self._models.values())

    def errors(self) -> list[ScanError]:
        return list(self._errors)

    def get(self, model_id: str) -> RegisteredModel | None:
        return self._models.get(model_id)


_registry: Registry | None = None


def get_registry() -> Registry:
    """Process-wide registry; hot-reloads when the models directory changes."""
    global _registry
    if _registry is None:
        _registry = Registry(Path(get_settings().models_dir))
        _registry.scan()
    else:
        _registry.refresh_if_changed()
    return _registry


def reset_registry() -> None:
    """Drop the cached registry (tests and settings changes)."""
    global _registry
    _registry = None
