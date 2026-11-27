"""Live job events: workers publish to a Redis pub/sub channel per job, and
``WS /ws/jobs/{id}`` relays that channel to browsers."""

import base64
import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np
import redis
from numpy.typing import NDArray

from dryads.core.config import get_settings
from dryads.runners.vision.annotate import encode_jpeg
from dryads.runners.vision.infer import Detection

logger = logging.getLogger(__name__)

FRAME_PUBLISH_INTERVAL_S = 0.3


def channel_for(job_id: uuid.UUID) -> str:
    return f"dryads:jobs:{job_id}"


class JobEventPublisher:
    """Publishes job events to Redis pub/sub (consumed by the WS relay)."""

    def __init__(self, job_id: uuid.UUID) -> None:
        self._redis = redis.Redis.from_url(get_settings().redis_url)
        self._channel = channel_for(job_id)
        self._last_frame = 0.0

    def publish(self, payload: dict[str, Any]) -> None:
        try:
            self._redis.publish(self._channel, json.dumps(payload))
        except redis.RedisError:
            logger.warning("event publish failed", exc_info=True)

    def state(self, state: str) -> None:
        self.publish({"type": "state", "state": str(state), "t": datetime.now(UTC).isoformat()})

    def log(self, message: str) -> None:
        self.publish({"type": "log", "message": message, "t": datetime.now(UTC).isoformat()})

    def frame_due(self) -> bool:
        """True when the next frame() call would actually publish."""
        return time.monotonic() - self._last_frame >= FRAME_PUBLISH_INTERVAL_S

    def frame(
        self,
        annotated_bgr: NDArray[np.uint8],
        detections: list[Detection],
        state: str | None = None,
    ) -> None:
        """Publish an annotated preview frame, at most ~3 per second.

        ``state`` is the stream scheduler state for monitoring jobs; analysis
        jobs have none.
        """
        if not self.frame_due():
            return
        self._last_frame = time.monotonic()
        payload: dict[str, Any] = {
            "type": "frame",
            "jpeg": base64.b64encode(encode_jpeg(annotated_bgr, quality=70)).decode(),
            "detections": [d.to_dict() for d in detections],
            "t": datetime.now(UTC).isoformat(),
        }
        if state is not None:
            payload["state"] = str(state)
        self.publish(payload)

    def close(self) -> None:
        self._redis.close()
