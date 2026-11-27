"""Dramatiq actors. This module is the worker entrypoint: `dramatiq dryads.tasks`."""

import logging

import dramatiq
from dramatiq.brokers.redis import RedisBroker

from dryads.core.config import get_settings
from dryads.core.logging import configure_logging

configure_logging()

broker = RedisBroker(url=get_settings().redis_url)  # type: ignore[no-untyped-call]
dramatiq.set_broker(broker)

logger = logging.getLogger(__name__)


@dramatiq.actor
def ping() -> None:
    """Round-trip liveness actor used by smoke tests."""
    logger.info("pong")


# Actors must be imported after the broker is set so they bind to it.
from dryads.tasks.detection import run_detection_job  # noqa: E402
from dryads.tasks.simulation import run_simulation_job  # noqa: E402
from dryads.tasks.stream import run_stream_job  # noqa: E402

__all__ = ["broker", "ping", "run_detection_job", "run_simulation_job", "run_stream_job"]
