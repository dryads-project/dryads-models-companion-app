"""Detection job execution.

Runs a registered vision model over an uploaded image, zip of images, or video
file, writing every detection above the low confidence floor to the feature
store — filtering happens at query time, not here (§4.2). Per processed frame
it stores two assets: the original frame (kind='frame', what the Analyze
canvas scrubs and draws client-side boxes over) and an annotated overlay
(kind='annotated_image'). A video source additionally yields one annotated
video of the whole clip (kind='annotated_video'): every source frame, with the
boxes of the most recent analysed frame drawn on the frames in between.

While it runs, the job publishes annotated preview frames on its event channel
so the Analyze page can show the analysis live.
"""

import asyncio
import logging
import tempfile
import uuid
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import dramatiq
import numpy as np
from geoalchemy2 import WKTElement
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from dryads.core.config import get_settings
from dryads.geo import bottom_centre, build_projector
from dryads.models.orm import Asset, Feature, Job, Source
from dryads.registry import get_registry
from dryads.runners.vision.annotate import draw_detections, encode_jpeg
from dryads.runners.vision.infer import Detection, get_runner
from dryads.runners.vision.video import H264Writer
from dryads.storage import get_storage
from dryads.tasks.events import JobEventPublisher

logger = logging.getLogger(__name__)

# Store everything at or above this; the manifest's nms.conf is only the display default.
CONF_FLOOR = 0.05

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
DEFAULT_FRAME_STRIDE = 15


@dataclass(frozen=True)
class WorkFrame:
    index: int  # dense 0..n over processed frames
    label: str  # file name, or video name + source frame number
    image: NDArray[np.uint8]
    time_s: float | None  # position within a video, None for still images
    total_hint: int | None  # for progress; None when the video length is unknown
    # Video only. Frames between strides are not analysed; they are yielded so
    # the annotated video contains every source frame.
    analysed: bool = True
    position: int = 0  # source frame number
    fps: float | None = None


@dramatiq.actor(max_retries=0, time_limit=30 * 60 * 1000)
def run_detection_job(job_id: str) -> None:
    asyncio.run(execute_detection_job(uuid.UUID(job_id)))


async def execute_detection_job(job_id: uuid.UUID) -> None:
    """Async entrypoint; owns its engine so it is safe under any event loop."""
    engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status != "queued":
                logger.warning("job %s missing or not queued; skipping", job_id)
                return
            job.status = "running"
            job.started_at = datetime.now(UTC)
            await session.commit()
            try:
                await _run(session, job)
            except _JobCancelled:
                logger.info("job %s cancelled; stopping", job_id)
                await session.rollback()
            except Exception as exc:
                logger.exception("job %s failed", job_id)
                await session.rollback()
                job = await session.get(Job, job_id)
                if job is not None:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = datetime.now(UTC)
                    await session.commit()
    finally:
        await engine.dispose()


class _JobCancelled(Exception):
    pass


async def _check_cancelled(session: AsyncSession, job_id: uuid.UUID) -> None:
    status = (
        await session.execute(select(Job.status).where(Job.id == job_id))
    ).scalar_one_or_none()
    if status is None or status == "cancelled":
        raise _JobCancelled


def _collect_images(source_path: Path, workdir: Path) -> list[Path]:
    if source_path.suffix.lower() == ".zip":
        extracted = workdir / "extracted"
        extracted.mkdir()
        with zipfile.ZipFile(source_path) as archive:
            for name in sorted(archive.namelist()):
                base = Path(name).name
                if (
                    Path(name).suffix.lower() not in IMAGE_SUFFIXES
                    or name.startswith("__MACOSX")
                    or base.startswith("._")  # macOS resource forks
                ):
                    continue
                target = extracted / base
                if target.exists():
                    # Same file name in two folders: keep both, flattened.
                    flat = "_".join(Path(name).parts)
                    target = extracted / flat
                target.write_bytes(archive.read(name))
        images = sorted(extracted.iterdir())
        if not images:
            raise ValueError("zip archive contains no images")
        return images
    return [source_path]


def _iter_image_frames(paths: list[Path]) -> Iterator[WorkFrame]:
    index = 0
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            logger.warning("skipping unreadable file %s", path.name)
            continue
        yield WorkFrame(
            index=index,
            label=path.name,
            image=np.asarray(image, dtype=np.uint8),
            time_s=None,
            total_hint=len(paths),
        )
        index += 1


def _iter_video_frames(path: Path, stride: int) -> Iterator[WorkFrame]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # Every frame has to be decoded even when most are skipped by the
        # stride; frame/slice threading makes that several times faster.
        stream.thread_type = "AUTO"
        total = -(-int(stream.frames or 0) // stride) or None
        fps = float(stream.average_rate or 25)
        index = 0
        for source_frame, frame in enumerate(container.decode(stream)):
            analysed = source_frame % stride == 0
            yield WorkFrame(
                index=index if analysed else -1,
                label=f"{path.name}#{source_frame}",
                image=np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8),
                time_s=float(frame.time) if frame.time is not None else None,
                total_hint=total,
                analysed=analysed,
                position=source_frame,
                fps=fps,
            )
            if analysed:
                index += 1


def _iter_frames(source_path: Path, workdir: Path, stride: int) -> Iterator[WorkFrame]:
    if source_path.suffix.lower() in VIDEO_SUFFIXES:
        return _iter_video_frames(source_path, stride)
    return _iter_image_frames(_collect_images(source_path, workdir))


async def _run(session: AsyncSession, job: Job) -> None:
    source = await session.get(Source, job.source_id)
    if source is None:
        raise ValueError(f"source {job.source_id} no longer exists")
    if source.kind != "upload":
        raise ValueError(
            "only uploaded sources can be analyzed as jobs; "
            "stream sources are handled by the Monitor runner (M5)"
        )
    model = get_registry().get(job.model_id)
    if model is None:
        raise ValueError(f"model '{job.model_id}' is not registered")
    assert model.manifest.output is not None  # validated for detect tasks
    display_conf = model.manifest.output.nms.conf

    runner = get_runner(model, conf_floor=CONF_FLOOR)
    storage = get_storage()
    started = job.started_at or datetime.now(UTC)
    stride = max(1, int(job.params.get("frame_stride", DEFAULT_FRAME_STRIDE)))
    projector_config = job.params.get("projector")
    projector = build_projector(projector_config)  # NullProjector when not configured
    processed = 0
    publisher = JobEventPublisher(job.id)
    video_writer: H264Writer | None = None
    shown: list[Detection] = []  # boxes carried onto the frames between strides

    with tempfile.TemporaryDirectory(prefix="dryads-job-") as tmp:
        workdir = Path(tmp)
        # Final path component only: the name came from an upload.
        local = workdir / (Path(source.filename or "").name or "source.bin")
        storage.download_to(source.uri, local)

        for frame in _iter_frames(local, workdir, stride):
            if not frame.analysed:
                # In-between video frame: only drawn into the annotated video.
                if video_writer is not None:
                    video_writer.add(
                        draw_detections(frame.image, shown, min_confidence=display_conf),
                        frame.position,
                    )
                continue
            await _check_cancelled(session, job.id)

            detections = runner.infer_array(frame.image)
            height, width = frame.image.shape[:2]
            attrs: dict[str, object] = {
                "file": frame.label,
                "image_width": width,
                "image_height": height,
                "conf_default": display_conf,
            }
            if frame.time_s is not None:
                attrs["time_s"] = frame.time_s
            if projector_config is not None:
                attrs["projector"] = projector_config  # §3.3: record type and parameters
            detection_time = (
                started + timedelta(seconds=frame.time_s) if frame.time_s is not None else started
            )

            rows = []
            for det in detections:
                # Bottom-centre of the box: the point most likely on the ground.
                point = projector.project(*bottom_centre((det.x1, det.y1, det.x2, det.y2)))
                geom = (
                    WKTElement(f"POINT({point[0]} {point[1]})", srid=4326)
                    if point is not None
                    else None
                )
                rows.append(
                    Feature(
                        job_id=job.id,
                        model_id=job.model_id,
                        kind="detection",
                        class_id=det.class_id,
                        class_name=det.class_name,
                        confidence=det.confidence,
                        geom=geom,
                        pixel_bbox=[det.x1, det.y1, det.x2, det.y2],
                        frame_index=frame.index,
                        t=detection_time,
                        attrs=attrs,
                    )
                )
            session.add_all(rows)

            frame_key = f"jobs/{job.id}/frames/{frame.index:06d}.jpg"
            storage.put_bytes(frame_key, encode_jpeg(frame.image), content_type="image/jpeg")
            session.add(
                Asset(
                    job_id=job.id,
                    kind="frame",
                    s3_key=frame_key,
                    content_type="image/jpeg",
                    frame_index=frame.index,
                )
            )
            annotated = draw_detections(frame.image, detections, min_confidence=display_conf)
            annotated_key = f"jobs/{job.id}/annotated/{frame.index:06d}.jpg"
            storage.put_bytes(annotated_key, encode_jpeg(annotated), content_type="image/jpeg")
            session.add(
                Asset(
                    job_id=job.id,
                    kind="annotated_image",
                    s3_key=annotated_key,
                    content_type="image/jpeg",
                    frame_index=frame.index,
                )
            )

            publisher.frame(annotated, [d for d in detections if d.confidence >= display_conf])
            if frame.fps is not None:
                if video_writer is None:
                    video_writer = H264Writer(workdir / "annotated.mp4", frame.fps)
                video_writer.add(annotated, frame.position)
                shown = detections

            processed += 1
            if frame.total_hint:
                job.progress = min(0.99, processed / frame.total_hint)
            await session.commit()

        publisher.close()
        if video_writer is not None and video_writer.close():
            video_key = f"jobs/{job.id}/annotated.mp4"
            storage.put_file(video_key, video_writer.path, content_type="video/mp4")
            session.add(
                Asset(
                    job_id=job.id,
                    kind="annotated_video",
                    s3_key=video_key,
                    content_type="video/mp4",
                )
            )

    if processed == 0:
        raise ValueError("source contained no processable frames")
    job.status = "completed"
    job.progress = 1.0
    job.finished_at = datetime.now(UTC)
    await session.commit()
    logger.info("job %s completed over %d frame(s)", job.id, processed)
