from functools import lru_cache

import redis
import redis.asyncio as aioredis

from backend.core.config import settings

# The broker Redis also carries the app's own small shared state (task
# ownership, run events, heartbeats, live progress) - one Redis to operate.


@lru_cache(maxsize=1)
def redis_client() -> redis.Redis:
    """Process-wide sync client (thread-safe, pooled)."""
    return redis.Redis.from_url(settings.celery_broker_url, decode_responses=True)


def async_redis_client() -> aioredis.Redis:
    """A new async client - the caller owns it and must close it."""
    return aioredis.Redis.from_url(settings.celery_broker_url, decode_responses=True)
