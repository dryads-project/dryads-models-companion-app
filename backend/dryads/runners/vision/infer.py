"""Vision inference: manifest-driven preprocess -> ONNX session -> decode -> map back."""

import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from dryads.decoders import resolve_decoder
from dryads.registry.loader import RegisteredModel
from dryads.runners.vision.preprocess import boxes_to_original, preprocess
from dryads.runners.vision.session import build_session


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VisionRunner:
    """Holds one loaded session for a registered detection model.

    ``conf_floor`` lowers the decode-time confidence threshold below the
    manifest default (never raises it). Jobs run with a low floor so every
    plausible detection is stored; filtering happens at query time (§4.2).
    """

    def __init__(self, model: RegisteredModel, conf_floor: float | None = None) -> None:
        manifest = model.manifest
        if manifest.task == "simulate":
            raise ValueError(f"model '{manifest.id}' is a simulation model, not a vision model")
        if manifest.task == "segment":
            raise NotImplementedError(
                "segmentation runner is not implemented yet: no segmentation model has been "
                "delivered to specify the output contract against"
            )
        if manifest.input is None or manifest.output is None or manifest.classes is None:
            # Unreachable for validated manifests; guards direct construction.
            raise ValueError(f"model '{manifest.id}' lacks input/output/classes blocks")
        self.model = model
        self.input_spec = manifest.input
        output_spec = manifest.output
        if conf_floor is not None and conf_floor < output_spec.nms.conf:
            output_spec = output_spec.model_copy(
                update={"nms": output_spec.nms.model_copy(update={"conf": conf_floor})}
            )
        self.output_spec = output_spec
        self.classes = manifest.classes
        self.decode = resolve_decoder(manifest.output, model.path)
        self.session = build_session(model)
        self.input_name: str = self.session.get_inputs()[0].name

    def infer_array(self, image_bgr: NDArray[np.uint8]) -> list[Detection]:
        tensor, params = preprocess(image_bgr, self.input_spec)
        outputs = self.session.run(None, {self.input_name: tensor})
        input_size = (self.input_spec.width, self.input_spec.height)
        raw = self.decode(outputs, self.output_spec, len(self.classes), input_size)
        mapped = boxes_to_original(raw, params)
        detections = []
        for x1, y1, x2, y2, conf, class_id in mapped.tolist():
            cid = int(class_id)
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=self.classes.get(cid, str(cid)),
                    confidence=float(conf),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                )
            )
        return detections

    def infer_path(self, path: Path) -> list[Detection]:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot read image: {path}")
        return self.infer_array(np.asarray(image, dtype=np.uint8))


# Loading an ONNX model costs far more than running it on a single image, and
# jobs for the same model tend to come in runs. Keep the last few sessions
# alive per worker process. ONNX Runtime sessions are safe to share between
# threads; the key includes file mtimes so replaced weights are reloaded.
_RUNNER_CACHE_SIZE = 2
_RunnerKey = tuple[str, tuple[tuple[str, float], ...], float | None]
_runner_cache: OrderedDict[_RunnerKey, VisionRunner] = OrderedDict()
_runner_cache_lock = threading.Lock()


def get_runner(model: RegisteredModel, conf_floor: float | None = None) -> VisionRunner:
    """A cached ``VisionRunner`` for this model directory as it is on disk now."""
    files = tuple(
        sorted((f.name, f.stat().st_mtime) for f in model.path.iterdir() if f.is_file())
    )
    key: _RunnerKey = (str(model.path), files, conf_floor)
    with _runner_cache_lock:
        runner = _runner_cache.get(key)
        if runner is None:
            runner = VisionRunner(model, conf_floor=conf_floor)
            _runner_cache[key] = runner
            while len(_runner_cache) > _RUNNER_CACHE_SIZE:
                _runner_cache.popitem(last=False)
        else:
            _runner_cache.move_to_end(key)
        return runner
