"""Decoder for YOLOv8/v9-style output: [1, 4+nc, anchors], boxes as xywh, no objectness.

This is the layout the Dryads fire/smoke and waste models export to.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dryads.decoders.base import EMPTY_DETECTIONS, DecoderError, assert_layout
from dryads.decoders.nms import class_aware_nms
from dryads.registry.manifest import OutputSpec


def xywh_to_xyxy(boxes: NDArray[Any]) -> NDArray[np.float32]:
    half_wh = boxes[:, 2:4] / 2.0
    return np.asarray(
        np.concatenate([boxes[:, :2] - half_wh, boxes[:, :2] + half_wh], axis=1),
        dtype=np.float32,
    )


def decode(
    outputs: Sequence[NDArray[Any]],
    spec: OutputSpec,
    num_classes: int,
    input_size: tuple[int, int],
) -> NDArray[np.float32]:
    if len(outputs) < 1:
        raise DecoderError("yolo_v8 expects at least one output tensor, got none")
    pred = np.asarray(outputs[0], dtype=np.float32)
    if spec.layout is not None:
        assert_layout(pred.shape, spec.layout, num_classes)
    if pred.ndim != 3 or pred.shape[0] != 1 or pred.shape[1] != 4 + num_classes:
        raise DecoderError(
            f"yolo_v8 expects shape [1, 4+nc, anchors] = [1, {4 + num_classes}, n], "
            f"got {tuple(pred.shape)}"
        )

    pred2d = pred[0].transpose()  # [anchors, 4+nc]
    class_scores = pred2d[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

    mask = confidences >= spec.nms.conf
    if not bool(mask.any()):
        return EMPTY_DETECTIONS
    boxes = xywh_to_xyxy(pred2d[mask, :4])
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    keep = class_aware_nms(
        boxes, confidences, class_ids, spec.nms.iou, spec.nms.max_det, spec.nms.class_agnostic
    )
    return np.asarray(
        np.concatenate(
            [boxes[keep], confidences[keep, None], class_ids[keep, None].astype(np.float32)],
            axis=1,
        ),
        dtype=np.float32,
    )
