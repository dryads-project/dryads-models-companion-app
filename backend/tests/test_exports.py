import io
import uuid
import zipfile
from typing import Any

import pytest

from dryads.api.exports import build_coco, build_csv, build_yolo_zip
from dryads.models import Feature

CLASSES = {0: "smoke", 1: "fire"}
JOB_ID = uuid.uuid4()


def make_feature(**overrides: Any) -> Feature:
    values: dict[str, Any] = {
        "job_id": JOB_ID,
        "model_id": "toy-detect",
        "kind": "detection",
        "class_id": 0,
        "class_name": "smoke",
        "confidence": 0.9,
        "pixel_bbox": [10.0, 20.0, 50.0, 80.0],
        "frame_index": 0,
        "attrs": {"file": "a.png", "image_width": 100, "image_height": 200},
    }
    values.update(overrides)
    return Feature(**values)


FEATURES = [
    make_feature(),
    make_feature(class_id=1, class_name="fire", confidence=0.4, pixel_bbox=[0.0, 0.0, 20.0, 20.0]),
    make_feature(
        frame_index=1,
        attrs={"file": "b.png", "image_width": 100, "image_height": 200},
        pixel_bbox=[30.0, 30.0, 60.0, 90.0],
    ),
]


class TestCoco:
    def test_structure(self) -> None:
        coco = build_coco(FEATURES, CLASSES)
        assert [img["file_name"] for img in coco["images"]] == ["a.png", "b.png"]
        assert coco["images"][0]["width"] == 100
        assert coco["images"][0]["height"] == 200
        assert [c["name"] for c in coco["categories"]] == ["smoke", "fire"]
        assert len(coco["annotations"]) == 3

    def test_bbox_is_xywh(self) -> None:
        coco = build_coco(FEATURES, CLASSES)
        first = coco["annotations"][0]
        assert first["bbox"] == [10.0, 20.0, 40.0, 60.0]
        assert first["area"] == 40.0 * 60.0
        assert first["image_id"] == 1
        assert coco["annotations"][2]["image_id"] == 2


class TestYolo:
    def test_zip_contents(self) -> None:
        payload = build_yolo_zip(FEATURES, CLASSES)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = set(archive.namelist())
            assert names == {"classes.txt", "labels/a.txt", "labels/b.txt"}
            assert archive.read("classes.txt").decode() == "smoke\nfire\n"
            lines = archive.read("labels/a.txt").decode().strip().splitlines()
            assert len(lines) == 2
            class_id, cx, cy, w, h = lines[0].split()
            assert class_id == "0"
            assert float(cx) == pytest.approx(30 / 100)
            assert float(cy) == pytest.approx(50 / 200)
            assert float(w) == pytest.approx(40 / 100)
            assert float(h) == pytest.approx(60 / 200)


class TestCsv:
    def test_rows(self) -> None:
        rows = build_csv(FEATURES).strip().splitlines()
        assert len(rows) == 4
        assert rows[0].startswith("id,frame_index,file,class_id")
        assert "a.png" in rows[1]
        assert "b.png" in rows[3]


def test_yolo_video_frames_get_one_label_file_each() -> None:
    # Video frames are labelled "<file>#<source frame>"; they must not all
    # collapse onto a single labels/<file>.txt entry.
    features = [
        make_feature(
            frame_index=i,
            attrs={"file": f"clip.mp4#{i * 15}", "image_width": 100, "image_height": 200},
        )
        for i in range(3)
    ]
    archive = zipfile.ZipFile(io.BytesIO(build_yolo_zip(features, CLASSES)))
    labels = sorted(n for n in archive.namelist() if n.startswith("labels/"))
    assert labels == [
        "labels/clip_000000.txt",
        "labels/clip_000015.txt",
        "labels/clip_000030.txt",
    ]


def test_yolo_same_stem_images_do_not_collide() -> None:
    features = [
        make_feature(frame_index=0, attrs={"file": "a.png", "image_width": 10, "image_height": 10}),
        make_feature(frame_index=1, attrs={"file": "a.jpg", "image_width": 10, "image_height": 10}),
    ]
    archive = zipfile.ZipFile(io.BytesIO(build_yolo_zip(features, CLASSES)))
    labels = [n for n in archive.namelist() if n.startswith("labels/")]
    assert len(labels) == len(set(labels)) == 2
