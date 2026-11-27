"""WebSocket relay: Redis pub/sub job events -> connected clients."""

import asyncio
import contextlib
import json
import secrets
import uuid

import redis.asyncio as aioredis
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from dryads.core.config import get_settings
from dryads.tasks.events import channel_for

router = APIRouter()

PING_INTERVAL_S = 15


@router.websocket("/ws/jobs/{job_id}")
async def job_events(websocket: WebSocket, job_id: uuid.UUID) -> None:
    settings = get_settings()
    supplied = websocket.query_params.get("token", "")
    if settings.api_token and not secrets.compare_digest(
        supplied.encode(), settings.api_token.encode()
    ):
        await websocket.close(code=4401, reason="missing or invalid token")
        return
    await websocket.accept()

    client = aioredis.from_url(settings.redis_url)
    pubsub = client.pubsub()
    await pubsub.subscribe(channel_for(job_id))
    try:
        while True:
            message = await pubsub.get_message(
                ignore_subscribe_messages=True, timeout=PING_INTERVAL_S
            )
            if message is None:
                # Keepalive; also surfaces dead client sockets as send errors.
                await websocket.send_text(json.dumps({"type": "ping"}))
                continue
            data = message["data"]
            await websocket.send_text(data.decode() if isinstance(data, bytes) else str(data))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        with contextlib.suppress(Exception):
            await pubsub.unsubscribe()
            await pubsub.aclose()
            await client.aclose()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(websocket.close(), timeout=1)
