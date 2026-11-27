"""Model manifest schema and loading.

Every model directory contains a ``model.yaml`` validated against these models.
Invalid manifests are refused at registry-scan time with a precise reason; they
never become partially-registered models.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MANIFEST_NAME = "model.yaml"


class ManifestError(Exception):
    """A model.yaml could not be parsed or validated."""


class NMSSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iou: float = Field(default=0.45, ge=0.0, le=1.0)
    conf: float = Field(default=0.25, ge=0.0, le=1.0)
    class_agnostic: bool = False
    max_det: int = Field(default=300, gt=0)


class RuntimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["onnx", "torchscript", "torch_pickle"]
    file: str
    # Tried in order; the first provider available in this deployment wins.
    providers: list[str] = ["CPUExecutionProvider"]


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    layout: Literal["NCHW", "NHWC"] = "NCHW"
    color: Literal["RGB", "BGR"] = "RGB"
    letterbox: bool = True
    pad_value: int = Field(default=114, ge=0, le=255)
    scale: float = 1.0 / 255.0
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)

    @field_validator("std")
    @classmethod
    def _std_nonzero(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(v == 0 for v in value):
            raise ValueError("std must not contain zeros")
        return value


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Named entry in dryads.decoders, or "custom" to load `decode()` from
    # `decoder_file` inside the model directory.
    decoder: str
    # Documentation of the expected output shape, e.g. "1,4+nc,8400".
    # Tokens: integers, "nc" (number of classes), "n" (any size), joined by "+".
    # The decoder asserts the actual tensor against it when present.
    layout: str | None = None
    nms: NMSSpec = NMSSpec()
    decoder_file: str = "decoder.py"


class SimulationGrid(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area_m: float = Field(default=3000.0, gt=0)
    fine_cell_m: float = Field(default=20.0, gt=0)
    coarse_cell_m: float = Field(default=100.0, gt=0)

    @model_validator(mode="after")
    def _divisible(self) -> "SimulationGrid":
        fine = round(self.area_m / self.fine_cell_m)
        coarse = round(self.area_m / self.coarse_cell_m)
        if coarse == 0 or fine % coarse != 0:
            raise ValueError("fine grid must divide exactly into the coarse grid")
        return self


class SimulationTime(BaseModel):
    model_config = ConfigDict(extra="forbid")

    physics_dt_min: int = Field(default=5, gt=0)
    history_offsets_min: list[int] = [30, 60]
    horizons_min: list[int] = [60, 120]

    @model_validator(mode="after")
    def _schedule_sane(self) -> "SimulationTime":
        if len(self.history_offsets_min) < 2:
            raise ValueError("need at least 2 history offsets")
        if sorted(self.history_offsets_min) != self.history_offsets_min:
            raise ValueError("history_offsets_min must be ascending")
        if len(self.horizons_min) < 1 or sorted(self.horizons_min) != self.horizons_min:
            raise ValueError("horizons_min must be non-empty and ascending")
        offsets = self.history_offsets_min + [
            self.history_offsets_min[-1] + h for h in self.horizons_min
        ]
        misaligned = [m for m in offsets if m % self.physics_dt_min != 0]
        if misaligned:
            raise ValueError(f"offsets not aligned to physics_dt_min: {misaligned}")
        return self


class SimulationSpec(BaseModel):
    """Schema derived from the delivered model (docs/fire-evolution-analysis.md §12)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["hybrid_increment_transformer"]
    # Files that must ship next to the weights; loaded by the runner.
    sidecars: list[str] = ["run_metadata.json", "preprocess_spec.json"]
    grid: SimulationGrid = SimulationGrid()
    time: SimulationTime = SimulationTime()
    mask_threshold: float = Field(default=0.4, gt=0, lt=1)


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str
    version: str
    description: str = ""
    task: Literal["detect", "segment", "simulate"]
    modality: Literal["image", "geospatial"]
    runtime: RuntimeSpec

    # detect / segment only:
    input: InputSpec | None = None
    output: OutputSpec | None = None
    classes: dict[int, str] | None = None
    postprocess: dict[str, Any] | None = None

    # simulate only. Shape derived from the delivered model in M6.
    simulation: SimulationSpec | None = None

    metrics: dict[str, Any] = {}
    # Optional: a manifest may state the licence of the weights or leave it out.
    license: str | None = None
    citation: str | None = None
    authors: list[str] = []

    @model_validator(mode="after")
    def _fields_match_task(self) -> "Manifest":
        if self.task in ("detect", "segment"):
            missing = [f for f in ("input", "output", "classes") if getattr(self, f) is None]
            if missing:
                raise ValueError(f"task '{self.task}' requires: {', '.join(missing)}")
            if self.simulation is not None:
                raise ValueError(f"task '{self.task}' must not have a 'simulation' block")
        else:
            if self.simulation is None:
                raise ValueError("task 'simulate' requires a 'simulation' block")
            present = [f for f in ("input", "output", "classes") if getattr(self, f) is not None]
            if present:
                raise ValueError(
                    f"task 'simulate' replaces {', '.join(present)} with the 'simulation' block"
                )
        return self


def _format_validation_error(error: ValidationError) -> str:
    lines = []
    for err in error.errors():
        location = ".".join(str(part) for part in err["loc"]) or "<root>"
        lines.append(f"{location}: {err['msg']}")
    return "; ".join(lines)


def load_manifest(path: Path) -> Manifest:
    """Parse and validate a model.yaml. Raises ManifestError with a precise reason."""
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ManifestError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError(f"{path} must contain a YAML mapping, got {type(raw).__name__}")
    try:
        return Manifest.model_validate(raw)
    except ValidationError as exc:
        raise ManifestError(f"invalid manifest {path}: {_format_validation_error(exc)}") from exc
