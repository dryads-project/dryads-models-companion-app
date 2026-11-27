"""Decoder for YOLOv4 Darknet ONNX exports.

Targets the common Darknet-to-ONNX converter convention (e.g.
Tianxiaomo/pytorch-YOLOv4, the ONNX model zoo yolov4): two output tensors,

- boxes: ``[1, n, 1, 4]`` or ``[1, n, 4]`` — xyxy, **normalized to 0..1** of
  the model input size
- confidences: ``[1, n, nc]`` — per-class scores (objectness already folded in)

Boxes are scaled to model-input pixels using the manifest input size. A
manifest ``output.layout`` (e.g. ``"1,n,1,4"``) is asserted against the boxes
tensor.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dryads.decoders.base import EMPTY_DETECTIONS, DecoderError, assert_layout
from dryads.decoders.nms import class_aware_nms
from dryads.registry.manifest import OutputSpec


def decode(
    outputs: Sequence[NDArray[Any]],
    spec: OutputSpec,
    num_classes: int,
    input_size: tuple[int, int],
) -> NDArray[np.float32]:
    if len(outputs) != 2:
        raise DecoderError(
            f"yolo_v4 expects two output tensors (boxes, confidences), got {len(outputs)}"
        )
    boxes = np.asarray(outputs[0], dtype=np.float32)
    scores = np.asarray(outputs[1], dtype=np.float32)

    if spec.layout is not None:
        assert_layout(boxes.shape, spec.layout, num_classes)
    if boxes.ndim == 4 and boxes.shape[2] == 1:
        boxes = boxes[:, :, 0, :]
    if boxes.ndim != 3 or boxes.shape[0] != 1 or boxes.shape[2] != 4:
        raise DecoderError(
            f"yolo_v4 expects boxes shaped [1, n, 1, 4] or [1, n, 4], got {tuple(boxes.shape)}"
        )
    if scores.ndim != 3 or scores.shape[0] != 1 or scores.shape[2] != num_classes:
        raise DecoderError(
            f"yolo_v4 expects confidences shaped [1, n, nc] = [1, n, {num_classes}], "
            f"got {tuple(scores.shape)}"
        )
    if boxes.shape[1] != scores.shape[1]:
        raise DecoderError(
            f"yolo_v4 boxes ({boxes.shape[1]}) and confidences ({scores.shape[1]}) "
            "disagree on anchor count"
        )

    class_scores = scores[0]  # [n, nc]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    mask = confidences >= spec.nms.conf
    if not bool(mask.any()):
        return EMPTY_DETECTIONS

    width, height = input_size
    scale = np.asarray([width, height, width, height], dtype=np.float32)
    kept_boxes = boxes[0][mask] * scale
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    keep = class_aware_nms(
        kept_boxes, confidences, class_ids, spec.nms.iou, spec.nms.max_det, spec.nms.class_agnostic
    )
    return np.asarray(
        np.concatenate(
            [kept_boxes[keep], confidences[keep, None], class_ids[keep, None].astype(np.float32)],
            axis=1,
        ),
        dtype=np.float32,
    )
