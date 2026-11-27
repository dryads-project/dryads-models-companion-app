import json
import time
import uuid

import pytest
import redis
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from dryads.api.app import create_app
from dryads.core.config import get_settings
from dryads.tasks.events import channel_for


def _publish_until_received(job_id: uuid.UUID, payload: str) -> None:
    client = redis.Redis.from_url(get_settings().redis_url)
    try:
        for _ in range(100):  # wait until the WS handler's subscription is live
            if client.publish(channel_for(job_id), payload) > 0:
                return
            time.sleep(0.05)
        raise AssertionError("WS handler never subscribed to the job channel")
    finally:
        client.close()


def _receive_skipping_pings(ws: object) -> dict[str, object]:
    for _ in range(5):
        message = json.loads(ws.receive_text())  # type: ignore[attr-defined]
        if message.get("type") != "ping":
            return dict(message)
    raise AssertionError("only pings received")


def test_ws_relays_job_events() -> None:
    job_id = uuid.uuid4()
    with TestClient(create_app()).websocket_connect(f"/ws/jobs/{job_id}") as ws:
        _publish_until_received(job_id, json.dumps({"type": "log", "message": "hello"}))
        assert _receive_skipping_pings(ws) == {"type": "log", "message": "hello"}


def test_ws_requires_token_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRYADS_API_TOKEN", "sekrit")
    get_settings.cache_clear()
    try:
        client = TestClient(create_app())
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/jobs/{uuid.uuid4()}"):
                pass
        job_id = uuid.uuid4()
        with client.websocket_connect(f"/ws/jobs/{job_id}?token=sekrit") as ws:
            _publish_until_received(job_id, json.dumps({"type": "log", "message": "authed"}))
            assert _receive_skipping_pings(ws)["message"] == "authed"
    finally:
        get_settings.cache_clear()
