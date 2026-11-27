import asyncio
import json
from typing import Any, Dict, FrozenSet, List, Optional

import redis.asyncio as aioredis
from fastapi import WebSocket, WebSocketDisconnect
from redis.asyncio.client import PubSub

from backend.core.config import settings
from backend.core.redis_store import async_redis_client
from common.training_progress import get_history

# Live progress of a run (epochs, subjects, benchmark combinations, ...), as
# published by the workers through common/training_progress.py. Purely a
# relay - the run's authoritative state is the Run row, not these events.

# The last event a run's progress stream will ever carry.
_FINAL_EVENT_TYPES: FrozenSet[str] = frozenset({'done', 'error', 'cancelled'})


def progress_history(task_id: str) -> List[Dict[str, Any]]:
    """Events already published - backfill for a popup opened mid-run."""
    return get_history(settings.celery_broker_url, task_id)


async def relay_progress(websocket: WebSocket, task_id: str) -> None:
    """Forwards live progress events to an accepted WebSocket until the run's final event or a disconnect."""
    client: aioredis.Redis = async_redis_client()
    pubsub: PubSub = client.pubsub()
    channel: str = f'training-progress:{task_id}'
    await pubsub.subscribe(channel)
    try:
        while True:
            message: Optional[Dict[str, Any]] = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if message is None:
                # Idle tick - also gives us a chance to notice the browser
                # closing the socket even with no new event yet.
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                except asyncio.TimeoutError:
                    pass
                continue
            data: str = message['data']
            await websocket.send_text(data)
            if json.loads(data).get('type') in _FINAL_EVENT_TYPES:
                break
    except WebSocketDisconnect:
        pass
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.aclose()
        await client.aclose()
