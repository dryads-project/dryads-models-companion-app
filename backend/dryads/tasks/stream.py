"""Stream monitoring job: RTSP decode loop driving the three-state scheduler.

Inference cadence follows the scheduler (every ``idle_stride`` frames in IDLE,
every frame in SUSPECT/CONFIRMED); between inference passes the tracker
interpolates boxes.

The loop stays live: a reader thread decodes continuously and keeps only the
newest frame, so when inference is slower than the camera the surplus frames
are dropped instead of queued. Without that, the view, the state badge and the
clips fall further behind the camera for as long as a detection lasts.

CONFIRMED starts a recording that is uploaded as a ``confirmation_clip`` asset
when the state decays. Live events (state changes,
annotated frames, logs) are published to Redis pub/sub and relayed to clients
by ``WS /ws/jobs/{id}``.

Job params:
  scheduler: {idle_stride, conf_low, confirm_k, confirm_m, quiet_passes}
  max_seconds: stop after this long (default: run until cancelled)
"""

import asyncio
import logging
import tempfile
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dramatiq
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from dryads.core.config import get_settings
from dryads.models.orm import Asset, Feature, Job, Source
from dryads.registry import get_registry
from dryads.runners.vision.annotate import draw_detections
from dryads.runners.vision.infer import get_runner
from dryads.runners.vision.scheduler import SchedulerConfig, StreamScheduler, StreamState
from dryads.runners.vision.tracker import LinearMotionTracker
from dryads.runners.vision.video import H264Writer
from dryads.storage import get_storage
from dryads.tasks.detection import CONF_FLOOR
from dryads.tasks.events import JobEventPublisher

logger = logging.getLogger(__name__)

CANCEL_CHECK_INTERVAL_S = 2.0
OPEN_RETRIES = 15


class ClipRecorder:
    """One H.264 clip per CONFIRMED episode, written into ``directory``."""

    def __init__(self, directory: Path, fps: float) -> None:
        self._directory = directory
        self._fps = fps
        self._writer: H264Writer | None = None
        self._count = 0
        self._first_frame_no = 0

    @property
    def active(self) -> bool:
        return self._writer is not None

    def add(self, frame_bgr: NDArray[np.uint8], source_frame_no: int) -> None:
        """Append a frame. ``source_frame_no`` is its position in the camera
        stream: frames may have been skipped since the last one, and timing the
        clip by source position keeps playback at real speed."""
        if self._writer is None:
            self._count += 1
            self._writer = H264Writer(
                self._directory / f"confirmation_{self._count:03d}.mp4", self._fps
            )
            self._first_frame_no = source_frame_no
        self._writer.add(frame_bgr, source_frame_no - self._first_frame_no)

    def stop(self) -> Path | None:
        if self._writer is None:
            return None
        writer, self._writer = self._writer, None
        return writer.path if writer.close() else None


class LatestFrameReader:
    """Decodes a stream on a background thread and hands out only the newest frame.

    Every frame still has to be decoded (video codecs are inter-frame), but
    decoding is cheap next to inference. ``next()`` returns the most recent
    frame together with its 1-based position in the stream, so the caller can
    tell how many were skipped.
    """

    def __init__(self, container: Any, video: Any) -> None:
        self._container = container
        self._video = video
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._latest: tuple[int, Any] | None = None
        self._count = 0
        self.ended = False
        self.error: Exception | None = None
        self._thread = threading.Thread(
            target=self._pump, name="dryads-stream-reader", daemon=True
        )
        self._thread.start()

    def _pump(self) -> None:
        try:
            for frame in self._container.decode(self._video):
                if self._stop.is_set():
                    break
                with self._lock:
                    self._count += 1
                    self._latest = (self._count, frame)
                    self._ready.set()
        except Exception as exc:  # surfaced to the consumer via .error
            self.error = exc
        finally:
            with self._lock:
                self.ended = True
                self._ready.set()

    def next(self, timeout: float) -> tuple[int, Any] | None:
        """Newest unseen frame as (position, frame); None if none arrived in time."""
        self._ready.wait(timeout)
        with self._lock:
            item = self._latest
            self._latest = None
            if not self.ended:
                self._ready.clear()
        return item

    def close(self) -> None:
        self._stop.set()
        # decode() returns within the socket timeout even on a dead stream.
        self._thread.join(timeout=15)


@dramatiq.actor(max_retries=0, time_limit=7 * 24 * 60 * 60 * 1000)
def run_stream_job(job_id: str) -> None:
    asyncio.run(execute_stream_job(uuid.UUID(job_id)))


async def execute_stream_job(job_id: uuid.UUID) -> None:
    engine = create_async_engine(get_settings().database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    publisher = JobEventPublisher(job_id)
    try:
        async with factory() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status != "queued":
                logger.warning("stream job %s missing or not queued; skipping", job_id)
                return
            job.status = "running"
            job.started_at = datetime.now(UTC)
            await session.commit()
            try:
                await _run(session, job, publisher)
            except _StreamCancelled:
                await session.rollback()
                publisher.log("monitoring cancelled")
            except Exception as exc:
                logger.exception("stream job %s failed", job_id)
                await session.rollback()
                job = await session.get(Job, job_id)
                if job is not None:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = datetime.now(UTC)
                    await session.commit()
                publisher.log(f"failed: {exc}")
    finally:
        publisher.close()
        await engine.dispose()


class _StreamCancelled(Exception):
    pass


def _open_stream(url: str) -> Any:
    import av

    last_error: Exception | None = None
    for _ in range(OPEN_RETRIES):
        try:
            # "timeout" is the socket I/O timeout in microseconds (FFmpeg >= 5;
            # the older "stimeout" spelling is silently ignored there, which
            # left a dead camera hanging the worker forever).
            return av.open(
                url, options={"rtsp_transport": "tcp", "timeout": "5000000"}, timeout=10.0
            )
        except av.FFmpegError as exc:  # path may not be publishing yet
            last_error = exc
            time.sleep(1)
    raise ValueError(f"cannot open stream {url}: {last_error}")


async def _run(session: AsyncSession, job: Job, publisher: JobEventPublisher) -> None:
    source = await session.get(Source, job.source_id)
    if source is None or source.kind != "stream":
        raise ValueError("stream jobs require a stream source")
    model = get_registry().get(job.model_id)
    if model is None:
        raise ValueError(f"model '{job.model_id}' is not registered")
    assert model.manifest.output is not None
    display_conf = model.manifest.output.nms.conf

    runner = get_runner(model, conf_floor=CONF_FLOOR)
    scheduler = StreamScheduler(SchedulerConfig(**job.params.get("scheduler", {})))
    tracker = LinearMotionTracker()
    max_seconds = job.params.get("max_seconds")
    conf_low = scheduler.config.conf_low

    publisher.state(scheduler.state)
    publisher.log(f"monitoring {source.uri} with {job.model_id}")

    storage = get_storage()
    started_monotonic = time.monotonic()
    last_cancel_check = 0.0
    frame_no = 0
    frames_since_infer = 0
    clips = 0
    skipped = 0
    cancelled = False

    with tempfile.TemporaryDirectory(prefix="dryads-stream-") as tmp:
        container = _open_stream(source.uri)
        video = container.streams.video[0]
        fps = float(video.average_rate or 15)
        recorder = ClipRecorder(Path(tmp), fps=fps)

        async def finalize_clip() -> None:
            nonlocal clips
            path = recorder.stop()
            if path is None:
                return
            clips += 1
            key = f"jobs/{job.id}/clips/{path.name}"
            storage.put_bytes(key, path.read_bytes(), content_type="video/mp4")
            session.add(
                Asset(job_id=job.id, kind="confirmation_clip", s3_key=key, content_type="video/mp4")
            )
            await session.commit()
            publisher.log(f"confirmation clip recorded: {path.name}")

        reader = LatestFrameReader(container, video)
        try:
            while True:
                # A short wait rather than blocking on the stream, so a stalled
                # camera cannot keep the job from being stopped.
                item = reader.next(timeout=0.5)
                now = time.monotonic()
                if max_seconds is not None and now - started_monotonic > float(max_seconds):
                    publisher.log("time limit reached")
                    break
                if now - last_cancel_check > CANCEL_CHECK_INTERVAL_S:
                    last_cancel_check = now
                    status = (
                        await session.execute(select(Job.status).where(Job.id == job.id))
                    ).scalar_one_or_none()
                    if status is None or status == "cancelled":
                        raise _StreamCancelled

                if item is None:
                    if reader.ended:
                        if reader.error is not None:
                            raise reader.error
                        break
                    continue
                source_frame_no, frame = item
                image = np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8)
                # frame_no is the position in the camera stream; anything
                # between the previous one and this was dropped to stay live.
                skipped += source_frame_no - frame_no - 1
                frames_since_infer += source_frame_no - frame_no
                frame_no = source_frame_no

                if scheduler.infer_due(frames_since_infer):
                    detections = runner.infer_array(image)
                    tracker.update(detections, frames_elapsed=frames_since_infer)
                    frames_since_infer = 0
                    transition = scheduler.observe(
                        any(d.confidence >= conf_low for d in detections)
                    )
                    if detections:
                        t = datetime.now(UTC)
                        session.add_all(
                            Feature(
                                job_id=job.id,
                                model_id=job.model_id,
                                kind="detection",
                                class_id=d.class_id,
                                class_name=d.class_name,
                                confidence=d.confidence,
                                pixel_bbox=[d.x1, d.y1, d.x2, d.y2],
                                frame_index=frame_no,
                                t=t,
                                attrs={"stream": source.uri, "state": scheduler.state.value},
                            )
                            for d in detections
                        )
                        await session.commit()
                    if transition is not None:
                        publisher.state(scheduler.state)
                        publisher.log(f"state -> {transition.value}")
                        if transition is not StreamState.CONFIRMED and recorder.active:
                            await finalize_clip()
                else:
                    detections = tracker.predict()

                # Annotating copies the frame; skip it for frames that are
                # neither recorded nor published (most of them, in IDLE).
                if scheduler.recording or publisher.frame_due():
                    annotated = draw_detections(image, detections, min_confidence=display_conf)
                    if scheduler.recording:
                        recorder.add(annotated, frame_no)
                    publisher.frame(annotated, detections, scheduler.state)
        except _StreamCancelled:
            cancelled = True
            raise
        finally:
            reader.close()
            container.close()
            if cancelled:
                # The job row (and its assets) are gone; just close the file.
                recorder.stop()
            else:
                await finalize_clip()

    job.status = "completed"
    job.finished_at = datetime.now(UTC)
    await session.commit()
    publisher.log(
        f"stream ended after {frame_no} frames "
        f"({skipped} skipped to stay live), {clips} clip(s)"
    )
