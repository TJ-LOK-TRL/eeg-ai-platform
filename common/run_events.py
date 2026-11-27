from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Dict, Literal, Optional, Type

import redis

# Transport for run lifecycle events, worker -> backend. Shared by the
# workers image (publishes, from Celery signal handlers) and the backend
# image (consumes, and is the only process that writes run state to
# Postgres) - only common/ crosses that boundary, see /Dockerfile.
#
# Two separate mechanisms, because they answer two different questions:
#
# - Events go on a Redis *Stream* (not pub/sub): a stream is durable and
#   read through a consumer group, so an event published while the backend
#   is down or restarting is still delivered once it comes back. Nothing a
#   worker reports can be lost, which is exactly what used to leave runs
#   stuck in 'running' forever.
#
# - Liveness is a heartbeat key with a TTL, refreshed by a background thread
#   for as long as the task runs. A worker that dies (crash, OOM, kill,
#   restart) can't publish a 'failed' event - but it also stops refreshing
#   its key, which then expires on its own; the backend's run monitor treats
#   a running run with no heartbeat as interrupted.

RUN_EVENTS_STREAM: str = 'run-events'
# Approximate cap on the stream length - consumed events are acknowledged
# and only kept around as a short audit tail, not as storage.
RUN_EVENTS_STREAM_MAXLEN: int = 10_000

HEARTBEAT_INTERVAL_SECONDS: float = 10.0
# Several missed beats before a run counts as dead, so a briefly busy Redis
# or a GIL-heavy training step never produces a false 'interrupted'.
HEARTBEAT_TTL_SECONDS: int = 60

RunEventType = Literal['started', 'succeeded', 'failed', 'cancelled']


@dataclass(frozen=True)
class RunEvent:
    type: RunEventType
    task_id: str
    # Celery task name - lets the backend interpret `payload` per run kind.
    task_name: str
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    # 'succeeded': the task's return value. 'failed': {'error': str}.
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(raw: str) -> RunEvent:
        data: Dict[str, Any] = json.loads(raw)
        return RunEvent(
            type=data['type'],
            task_id=data['task_id'],
            task_name=data['task_name'],
            at=data['at'],
            payload=data.get('payload') or {},
        )


def publish_run_event(redis_url: str, event: RunEvent) -> None:
    client: redis.Redis = redis.Redis.from_url(redis_url)
    client.xadd(RUN_EVENTS_STREAM, {'event': event.to_json()}, maxlen=RUN_EVENTS_STREAM_MAXLEN, approximate=True)


def heartbeat_key(task_id: str) -> str:
    return f'run-heartbeat:{task_id}'


class Heartbeat:
    """
    Keeps `run-heartbeat:<task_id>` alive while a task runs, from a daemon
    thread - so it keeps beating through phases that report no progress of
    their own (dataset download/caching, preprocessing, a long epoch).
    """

    def __init__(self, redis_url: str, task_id: str) -> None:
        self._client: redis.Redis = redis.Redis.from_url(redis_url)
        self._key: str = heartbeat_key(task_id)
        self._stop: threading.Event = threading.Event()
        self._thread: threading.Thread = threading.Thread(target=self._run, name=f'heartbeat-{task_id}', daemon=True)

    def start(self) -> None:
        # One beat synchronously, before the caller reports the run as
        # started - so a run is never 'running' without a live key.
        self._beat()
        self._thread.start()

    def stop(self) -> None:
        # The key is deliberately left to expire on its own rather than
        # deleted: the run's final event is still on its way through the
        # stream, and until the backend applies it the run is 'running' in
        # the database - a missing key in that window would read as a dead
        # worker.
        self._stop.set()
        self._thread.join(timeout=HEARTBEAT_INTERVAL_SECONDS)

    def _beat(self) -> None:
        self._client.set(self._key, '1', ex=HEARTBEAT_TTL_SECONDS)

    def _run(self) -> None:
        while not self._stop.wait(HEARTBEAT_INTERVAL_SECONDS):
            try:
                self._beat()
            except redis.RedisError:
                # Transient - the TTL tolerates several missed beats.
                continue

    def __enter__(self) -> Heartbeat:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.stop()
