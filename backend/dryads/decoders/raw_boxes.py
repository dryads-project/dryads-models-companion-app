"""Decoder for models whose output is already decoded and NMS'd: [n, 6] or [1, n, 6].

Columns: x1, y1, x2, y2, confidence, class_id — in model-input pixels.
Only the confidence floor and max_det are applied; no further NMS.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dryads.decoders.base import EMPTY_DETECTIONS, DecoderError, assert_layout
from dryads.registry.manifest import OutputSpec


def decode(
    outputs: Sequence[NDArray[Any]],
    spec: OutputSpec,
    num_classes: int,
    input_size: tuple[int, int],
) -> NDArray[np.float32]:
    if len(outputs) < 1:
        raise DecoderError("raw_boxes expects at least one output tensor, got none")
    pred = np.asarray(outputs[0], dtype=np.float32)
    if spec.layout is not None:
        assert_layout(pred.shape, spec.layout, num_classes)
    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    if pred.ndim != 2 or pred.shape[1] != 6:
        raise DecoderError(
            f"raw_boxes expects shape [n, 6] or [1, n, 6], got {tuple(pred.shape)}"
        )

    pred = pred[pred[:, 4] >= spec.nms.conf]
    if pred.shape[0] == 0:
        return EMPTY_DETECTIONS
    order = np.argsort(pred[:, 4])[::-1][: spec.nms.max_det]
    return np.asarray(pred[order], dtype=np.float32)
