import numpy as np

from dryads.decoders.nms import class_aware_nms, iou_one_to_many, nms

BOXES = np.asarray(
    [
        [0, 0, 10, 10],
        [1, 1, 11, 11],  # IoU ~0.68 with the first box
        [20, 20, 30, 30],
    ],
    dtype=np.float32,
)
SCORES = np.asarray([0.9, 0.8, 0.7], dtype=np.float32)


def test_iou_values() -> None:
    ious = iou_one_to_many(BOXES[0], BOXES[1:])
    assert ious[0] > 0.6
    assert ious[1] == 0.0


def test_nms_suppresses_overlap() -> None:
    keep = nms(BOXES, SCORES, iou_threshold=0.5, max_det=300)
    assert keep.tolist() == [0, 2]


def test_nms_keeps_all_below_threshold() -> None:
    keep = nms(BOXES, SCORES, iou_threshold=0.7, max_det=300)
    assert keep.tolist() == [0, 1, 2]


def test_nms_max_det() -> None:
    keep = nms(BOXES, SCORES, iou_threshold=0.5, max_det=1)
    assert keep.tolist() == [0]


def test_class_aware_keeps_cross_class_overlap() -> None:
    class_ids = np.asarray([0, 1, 0], dtype=np.int64)
    keep = class_aware_nms(
        BOXES, SCORES, class_ids, iou_threshold=0.5, max_det=300, class_agnostic=False
    )
    assert sorted(keep.tolist()) == [0, 1, 2]


def test_class_agnostic_suppresses_cross_class_overlap() -> None:
    class_ids = np.asarray([0, 1, 0], dtype=np.int64)
    keep = class_aware_nms(
        BOXES, SCORES, class_ids, iou_threshold=0.5, max_det=300, class_agnostic=True
    )
    assert keep.tolist() == [0, 2]
