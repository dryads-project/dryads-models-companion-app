"""Image preprocessing per the manifest input block, plus the inverse box mapping.

``preprocess`` returns the transform parameters alongside the tensor so that
detections (produced in model-input pixel space) can be mapped back to source
image coordinates with ``boxes_to_original``.
"""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from dryads.registry.manifest import InputSpec


@dataclass(frozen=True)
class TransformParams:
    gain_x: float
    gain_y: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int


def preprocess(
    image_bgr: NDArray[np.uint8], spec: InputSpec
) -> tuple[NDArray[np.float32], TransformParams]:
    orig_h, orig_w = image_bgr.shape[:2]

    if spec.letterbox:
        gain = min(spec.width / orig_w, spec.height / orig_h)
        new_w, new_h = max(1, round(orig_w * gain)), max(1, round(orig_h * gain))
        resized = np.asarray(
            cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )
        canvas = np.full((spec.height, spec.width, 3), spec.pad_value, dtype=np.uint8)
        pad_left = (spec.width - new_w) // 2
        pad_top = (spec.height - new_h) // 2
        canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
        image = canvas
        # Effective gain uses the rounded target size so the inverse mapping is exact.
        params = TransformParams(
            gain_x=new_w / orig_w,
            gain_y=new_h / orig_h,
            pad_x=float(pad_left),
            pad_y=float(pad_top),
            orig_w=orig_w,
            orig_h=orig_h,
        )
    else:
        image = np.asarray(
            cv2.resize(image_bgr, (spec.width, spec.height), interpolation=cv2.INTER_LINEAR),
            dtype=np.uint8,
        )
        params = TransformParams(
            gain_x=spec.width / orig_w,
            gain_y=spec.height / orig_h,
            pad_x=0.0,
            pad_y=0.0,
            orig_w=orig_w,
            orig_h=orig_h,
        )

    if spec.color == "RGB":
        image = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    mean = np.asarray(spec.mean, dtype=np.float32)
    std = np.asarray(spec.std, dtype=np.float32)
    array: NDArray[np.float32] = np.asarray(
        (image.astype(np.float32) * np.float32(spec.scale) - mean) / std, dtype=np.float32
    )
    if spec.layout == "NCHW":
        array = array.transpose(2, 0, 1)
    return np.ascontiguousarray(array[None, ...], dtype=np.float32), params


def boxes_to_original(detections: NDArray[Any], params: TransformParams) -> NDArray[np.float32]:
    """Map [n, 6] detections from model-input pixels back to source-image pixels."""
    out = np.asarray(detections, dtype=np.float32).copy()
    if out.shape[0] == 0:
        return out
    out[:, [0, 2]] = (out[:, [0, 2]] - params.pad_x) / params.gain_x
    out[:, [1, 3]] = (out[:, [1, 3]] - params.pad_y) / params.gain_y
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, params.orig_w)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, params.orig_h)
    return out
