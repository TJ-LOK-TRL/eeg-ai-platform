from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
from typing import Any, Dict, List, Optional, Tuple

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from backend.core.db import session_scope
from backend.modules.runs.lifecycle import RunLifecycle
from common.run_events import RUN_EVENTS_STREAM, RunEvent

logger: logging.Logger = logging.getLogger(__name__)

StreamEntry = Tuple[str, Dict[str, str]]

_GROUP: str = 'backend'
_BATCH: int = 50
_BLOCK_MS: int = 5000
# An entry delivered to some consumer but not acknowledged for this long
# belongs to a consumer that died mid-processing (e.g. a backend container
# that was recreated under a new hostname) - take it over.
_STALE_IDLE_MS: int = 60_000
_CLAIM_EVERY_SECONDS: float = 30.0


class RunEventConsumer:
    """
    Applies worker run events (see common/run_events.py) to the database.

    Reads the stream through a consumer group and acknowledges an event only
    after it has been committed, so an event is never lost - if the backend
    is down, crashes mid-batch or the database is unreachable, the event
    stays pending and is processed on the next attempt. Applying an event
    twice is harmless (RunLifecycle is idempotent). Several backend
    replicas can consume side by side; the group spreads events among them.
    """

    def __init__(self, redis_url: str, consumer_name: Optional[str] = None) -> None:
        self._redis_url: str = redis_url
        self._consumer: str = consumer_name or f'backend-{socket.gethostname()}'

    async def run(self) -> None:
        # The socket timeout must outlast a blocking read's own wait, or the
        # client gives up on every quiet XREADGROUP.
        client: aioredis.Redis = aioredis.Redis.from_url(
            self._redis_url, decode_responses=True, socket_timeout=_BLOCK_MS / 1000 + 10,
        )
        try:
            await self._ensure_group(client)
            # Anything this consumer received in a previous life but never
            # acknowledged comes first.
            while entries := await self._read(client, '0'):
                await self._process(client, entries)
            last_claim: float = 0.0
            while True:
                if time.monotonic() - last_claim >= _CLAIM_EVERY_SECONDS:
                    await self._claim_stale(client)
                    last_claim = time.monotonic()
                await self._process(client, await self._read(client, '>', block_ms=_BLOCK_MS))
        finally:
            await client.aclose()

    async def _ensure_group(self, client: aioredis.Redis) -> None:
        try:
            await client.xgroup_create(RUN_EVENTS_STREAM, _GROUP, id='0', mkstream=True)
        except ResponseError as exc:
            if 'BUSYGROUP' not in str(exc):
                raise

    async def _read(self, client: aioredis.Redis, from_id: str, block_ms: Optional[int] = None) -> List[StreamEntry]:
        response: Any = await client.xreadgroup(_GROUP, self._consumer, {RUN_EVENTS_STREAM: from_id}, count=_BATCH, block=block_ms)
        if not response:
            return []
        _stream, entries = response[0]
        return list(entries)

    async def _claim_stale(self, client: aioredis.Redis) -> None:
        response: Any = await client.xautoclaim(
            RUN_EVENTS_STREAM, _GROUP, self._consumer, min_idle_time=_STALE_IDLE_MS, start_id='0-0', count=_BATCH,
        )
        claimed: List[StreamEntry] = list(response[1]) if response else []
        if claimed:
            logger.info('Took over %d stale run event(s)', len(claimed))
            await self._process(client, claimed)

    async def _process(self, client: aioredis.Redis, entries: List[StreamEntry]) -> None:
        for entry_id, fields in entries:
            event: Optional[RunEvent] = self._decode(entry_id, fields)
            if event is not None:
                # Raises (and so leaves the entry pending, for a retry) if the
                # database is unavailable.
                await asyncio.to_thread(self._apply, event)
            await client.xack(RUN_EVENTS_STREAM, _GROUP, entry_id)

    @staticmethod
    def _decode(entry_id: str, fields: Optional[Dict[str, str]]) -> Optional[RunEvent]:
        try:
            return RunEvent.from_json((fields or {})['event'])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            # Malformed - retrying can't fix it, so acknowledge and move on.
            logger.error('Dropping malformed run event %s: %r', entry_id, fields)
            return None

    @staticmethod
    def _apply(event: RunEvent) -> None:
        with session_scope() as db:
            RunLifecycle(db).apply(event)
