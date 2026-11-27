"""M5 acceptance: a looping test RTSP source (published into MediaMTX) drives a
visible IDLE -> SUSPECT -> CONFIRMED transition and produces a recorded clip.

The toy model detects on every frame, so with confirm_k=2 the first inference
pass raises SUSPECT and the second confirms.
"""

import json
import threading
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import redis

from dryads.api.app import create_app
from dryads.core.config import get_settings
from dryads.tasks.events import channel_for
from dryads.tasks.stream import execute_stream_job

MEDIAMTX_URL = "rtsp://mediamtx:8554"


@pytest.fixture
async def client(db_env: str, registry_env: Path) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def publish_frames(url: str, stop: threading.Event, fps: int = 10) -> None:
    import av

    container = av.open(url, mode="w", format="rtsp", options={"rtsp_transport": "tcp"})
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = stream.height = 640
    stream.pix_fmt = "yuv420p"
    image = np.full((640, 640, 3), 90, dtype=np.uint8)
    pts = 0
    try:
        while not stop.is_set():
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = pts
            pts += 1
            for packet in stream.encode(frame):
                container.mux(packet)
            time.sleep(1 / fps)
    finally:
        container.close()


class EventCollector:
    """Subscribes to the job's Redis channel and gathers events in a thread."""

    def __init__(self, job_id: uuid.UUID) -> None:
        self._redis = redis.Redis.from_url(get_settings().redis_url)
        self._pubsub = self._redis.pubsub()
        self._pubsub.subscribe(channel_for(job_id))
        self.events: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def _collect(self) -> None:
        while not self._stop.is_set():
            message = self._pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
            if message is not None:
                self.events.append(json.loads(message["data"]))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._pubsub.close()
        self._redis.close()


class TestStreamAcceptance:
    async def test_rtsp_transition_and_clip(self, client: httpx.AsyncClient) -> None:
        url = f"{MEDIAMTX_URL}/test-{uuid.uuid4().hex[:8]}"
        source = (await client.post("/api/sources/stream", json={"url": url})).json()
        created = await client.post(
            "/api/jobs",
            json={
                "model_id": "toy-detect",
                "source_id": source["id"],
                "params": {
                    "scheduler": {
                        "idle_stride": 3,
                        "confirm_k": 2,
                        "confirm_m": 3,
                        "quiet_passes": 50,
                    },
                    "max_seconds": 6,
                },
            },
        )
        assert created.status_code == 201, created.text
        job_id = created.json()["id"]

        stop = threading.Event()
        publisher = threading.Thread(target=publish_frames, args=(url, stop), daemon=True)
        publisher.start()
        collector = EventCollector(uuid.UUID(job_id))
        try:
            time.sleep(1)  # let the RTSP path come up
            await execute_stream_job(uuid.UUID(job_id))
        finally:
            stop.set()
            publisher.join(timeout=5)
            time.sleep(0.5)
            collector.close()

        job = (await client.get(f"/api/jobs/{job_id}")).json()
        assert job["status"] == "completed", job["error"]

        # Visible state transition: IDLE at start, then SUSPECT, then CONFIRMED.
        states = [e["state"] for e in collector.events if e["type"] == "state"]
        assert states[:3] == ["IDLE", "SUSPECT", "CONFIRMED"], states

        # Live overlay frames were emitted with boxes.
        frames = [e for e in collector.events if e["type"] == "frame"]
        assert frames, "no frame events published"
        assert any(e["detections"] for e in frames)
        assert all("jpeg" in e for e in frames)

        # A confirmation clip was recorded and stored.
        assets = (await client.get(f"/api/jobs/{job_id}/assets")).json()
        clips = [a for a in assets if a["kind"] == "confirmation_clip"]
        assert len(clips) >= 1
        assert clips[0]["content_type"] == "video/mp4"

        # Features carry the scheduler state they were observed in.
        features = (await client.get(f"/api/jobs/{job_id}/features")).json()["features"]
        assert features
        assert {f["properties"]["attrs"]["state"] for f in features} <= {
            "IDLE",
            "SUSPECT",
            "CONFIRMED",
        }
