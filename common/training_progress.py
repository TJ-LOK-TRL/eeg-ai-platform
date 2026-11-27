from __future__ import annotations

import json
from typing import Any, Dict, List

import redis

# Redis-backed transport for live training progress, shared by the workers
# image (which publishes, from inside the training Celery task) and the
# backend image (which reads, to relay over its own WebSocket/REST
# endpoints). Neither image gets the other's package copied into its Docker
# build (see /Dockerfile) - only common/ crosses that boundary - so this
# logic lives here rather than in workers/experiment/progress.py, and each
# caller passes its own already-loaded settings.celery_broker_url in rather
# than this module importing either side's config.

_HISTORY_TTL_SECONDS: int = 3600


def _channel(task_id: str) -> str:
    return f'training-progress:{task_id}'


def _history_key(task_id: str) -> str:
    return f'training-progress-history:{task_id}'


def publish_progress(redis_url: str, task_id: str, payload: Dict[str, Any]) -> None:
    """
    Publish one progress event both to the live pub/sub channel (for
    WebSocket listeners currently attached) and to a capped history list (so
    a popup opened or reopened after some epochs already ran can backfill
    instead of showing a blank chart until the next event arrives).
    """
    client: redis.Redis = redis.Redis.from_url(redis_url)
    message: str = json.dumps(payload)
    client.publish(_channel(task_id), message)
    key: str = _history_key(task_id)
    client.rpush(key, message)
    client.expire(key, _HISTORY_TTL_SECONDS)


def get_history(redis_url: str, task_id: str) -> List[Dict[str, Any]]:
    client: redis.Redis = redis.Redis.from_url(redis_url)
    raw: List[bytes] = client.lrange(_history_key(task_id), 0, -1)
    return [json.loads(item) for item in raw]

