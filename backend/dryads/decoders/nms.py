"""Pure-numpy non-maximum suppression, shared by all decoders."""

from typing import Any

import numpy as np
from numpy.typing import NDArray


def iou_one_to_many(box: NDArray[Any], boxes: NDArray[Any]) -> NDArray[np.float32]:
    """IoU of one xyxy box against an [n, 4] array of xyxy boxes."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - intersection
    return np.asarray(
        np.where(union > 0, intersection / np.maximum(union, 1e-9), 0.0), dtype=np.float32
    )


def nms(
    boxes_xyxy: NDArray[Any],
    scores: NDArray[Any],
    iou_threshold: float,
    max_det: int,
) -> NDArray[np.intp]:
    """Return indices of kept boxes, highest score first."""
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0 and len(keep) < max_det:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        if rest.size == 0:
            break
        ious = iou_one_to_many(boxes_xyxy[best], boxes_xyxy[rest])
        order = rest[ious <= iou_threshold]
    return np.asarray(keep, dtype=np.intp)


def class_aware_nms(
    boxes_xyxy: NDArray[Any],
    scores: NDArray[Any],
    class_ids: NDArray[Any],
    iou_threshold: float,
    max_det: int,
    class_agnostic: bool,
) -> NDArray[np.intp]:
    """NMS that, unless class_agnostic, only suppresses boxes of the same class.

    Implemented by offsetting each class into its own disjoint coordinate region.
    """
    if class_agnostic or boxes_xyxy.shape[0] == 0:
        return nms(boxes_xyxy, scores, iou_threshold, max_det)
    span = float(boxes_xyxy.max()) + 1.0
    offsets = class_ids.astype(np.float32)[:, None] * span
    return nms(boxes_xyxy + offsets, scores, iou_threshold, max_det)
