"""Job exports: geojson | coco | yolo | csv.

Builders are pure functions over feature rows so they can be unit-tested
without a database.
"""

import csv
import io
import json
import uuid
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession

from dryads.api.jobs import _feature_geojson, _get_job_or_404, query_features
from dryads.core.db import get_session
from dryads.models import Feature
from dryads.registry import get_registry

router = APIRouter(prefix="/api/jobs", tags=["exports"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]

ExportFormat = Literal["geojson", "coco", "yolo", "csv"]


def _image_key(feature: Feature) -> tuple[int, str]:
    return (feature.frame_index or 0, str(feature.attrs.get("file", "")))


def _distinct_images(features: list[Feature]) -> list[tuple[tuple[int, str], Feature]]:
    """One representative feature per distinct source image, ordered by frame."""
    seen: dict[tuple[int, str], Feature] = {}
    for feature in features:
        seen.setdefault(_image_key(feature), feature)
    return sorted(seen.items(), key=lambda item: item[0])


def build_coco(features: list[Feature], classes: dict[int, str]) -> dict[str, Any]:
    images = []
    image_ids: dict[tuple[int, str], int] = {}
    for image_id, (key, sample) in enumerate(_distinct_images(features), start=1):
        image_ids[key] = image_id
        images.append(
            {
                "id": image_id,
                "file_name": key[1] or f"frame_{key[0]:06d}",
                "width": int(sample.attrs.get("image_width", 0)),
                "height": int(sample.attrs.get("image_height", 0)),
            }
        )
    annotations = []
    for annotation_id, feature in enumerate(
        (f for f in features if f.pixel_bbox is not None), start=1
    ):
        x1, y1, x2, y2 = feature.pixel_bbox  # type: ignore[misc]
        annotations.append(
            {
                "id": annotation_id,
                "image_id": image_ids[_image_key(feature)],
                "category_id": feature.class_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "score": feature.confidence,
            }
        )
    categories = [{"id": cid, "name": name} for cid, name in sorted(classes.items())]
    return {"images": images, "annotations": annotations, "categories": categories}


def _label_stem(key: tuple[int, str]) -> str:
    """Label-file stem for one image. Video frames are labelled
    ``clip.mp4#<source frame>``; every frame must get its own file."""
    frame_index, label = key
    if not label:
        return f"frame_{frame_index:06d}"
    name, _, source_frame = label.partition("#")
    stem = PurePosixPath(name).stem or f"frame_{frame_index:06d}"
    return f"{stem}_{int(source_frame):06d}" if source_frame.isdigit() else stem


def build_yolo_zip(features: list[Feature], classes: dict[int, str]) -> bytes:
    """One label file per image: `class cx cy w h`, normalized to image size."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "classes.txt", "".join(f"{name}\n" for _, name in sorted(classes.items()))
        )
        by_image: dict[tuple[int, str], list[Feature]] = defaultdict(list)
        for feature in features:
            by_image[_image_key(feature)].append(feature)
        used: set[str] = set()
        for key, sample in _distinct_images(features):
            width = float(sample.attrs.get("image_width", 0))
            height = float(sample.attrs.get("image_height", 0))
            if not width or not height:
                continue
            lines = []
            for feature in by_image[key]:
                if feature.pixel_bbox is None:
                    continue
                x1, y1, x2, y2 = feature.pixel_bbox
                cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                w, h = (x2 - x1) / width, (y2 - y1) / height
                lines.append(f"{feature.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            stem = _label_stem(key)
            if stem in used:  # two images that reduce to the same stem
                stem = f"{stem}_{key[0]:06d}"
            used.add(stem)
            archive.writestr(f"labels/{stem}.txt", "".join(lines))
    return buffer.getvalue()


def build_csv(features: list[Feature]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id", "frame_index", "file", "class_id", "class_name",
            "confidence", "x1", "y1", "x2", "y2", "t",
        ]
    )
    for feature in features:
        bbox: list[float | None] = (
            list(feature.pixel_bbox) if feature.pixel_bbox is not None else [None] * 4
        )
        writer.writerow(
            [
                feature.id,
                feature.frame_index,
                feature.attrs.get("file"),
                feature.class_id,
                feature.class_name,
                feature.confidence,
                *bbox,
                feature.t.isoformat() if feature.t else None,
            ]
        )
    return buffer.getvalue()


@router.get("/{job_id}/export")
async def export_job(
    job_id: uuid.UUID,
    session: SessionDep,
    format: ExportFormat = "geojson",
    min_conf: float | None = None,
    class_id: Annotated[list[int] | None, Query()] = None,
) -> Response:
    """Export a job's features. ``min_conf`` and (repeatable) ``class_id`` narrow
    the export the same way the Analyze filters narrow the view; with neither,
    everything stored above the confidence floor is exported."""
    job = await _get_job_or_404(session, job_id)
    rows = await query_features(session, job_id, min_conf=min_conf, class_ids=class_id)
    features = [row for row, _ in rows]

    registered = get_registry().get(job.model_id)
    if registered is not None and registered.manifest.classes is not None:
        classes = registered.manifest.classes
    else:  # model unregistered since the job ran; fall back to what the features carry
        classes = {
            f.class_id: f.class_name or str(f.class_id)
            for f in features
            if f.class_id is not None
        }

    stem = f"job-{job_id}"
    if format == "geojson":
        collection = {
            "type": "FeatureCollection",
            "features": [_feature_geojson(row, geom) for row, geom in rows],
        }
        return Response(
            json.dumps(collection),
            media_type="application/geo+json",
            headers={"Content-Disposition": f'attachment; filename="{stem}.geojson"'},
        )
    if format == "coco":
        return Response(
            json.dumps(build_coco(features, classes)),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}.coco.json"'},
        )
    if format == "yolo":
        return Response(
            build_yolo_zip(features, classes),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{stem}.yolo.zip"'},
        )
    return Response(
        build_csv(features),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{stem}.csv"'},
    )
