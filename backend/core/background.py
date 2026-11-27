from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

logger: logging.Logger = logging.getLogger(__name__)

# Long-lived background loops started with the app (see main.py's lifespan).
# A loop that raises is restarted after a backoff instead of dying silently -
# a dead run-event consumer would quietly bring back stuck runs.

_RESTART_BACKOFF_SECONDS: float = 5.0


async def supervise(name: str, loop_factory: Callable[[], Awaitable[None]]) -> None:
    while True:
        try:
            await loop_factory()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception('Background job %r crashed - restarting in %.0fs', name, _RESTART_BACKOFF_SECONDS)
            await asyncio.sleep(_RESTART_BACKOFF_SECONDS)


async def every(interval_seconds: float, job: Callable[[], None]) -> None:
    """Runs a blocking `job` (DB work) off the event loop, every `interval_seconds`."""
    while True:
        await asyncio.to_thread(job)
        await asyncio.sleep(interval_seconds)
