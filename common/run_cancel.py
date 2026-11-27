from __future__ import annotations

import redis

from common.training_progress import publish_progress

# A user's request to cancel a run: a flag in Redis that the backend sets and
# the run's worker reads. Shared by both images (only common/ crosses that
# boundary, see /Dockerfile). How the worker acts on it - stopping the run
# wherever it is - is workers/shared/cancel_watch.py; this module only holds
# the request itself.
#
# The flag, not Celery's revoke(), is what's authoritative: a revoke only
# lives in the memory of the workers that were up when it was sent, so a
# worker that restarts (or a message handed back to the queue after its
# worker died) never hears of it.

# A cancel request must outlive any chance of the cancelled task still
# starting: Redis hands a message a dead worker had reserved back to the
# queue only after the broker's visibility timeout, so the flag is kept well
# past that - it's one tiny key per cancelled run.
_CANCEL_TTL_SECONDS: int = 7 * 24 * 3600


def _cancel_key(task_id: str) -> str:
    return f'training-cancel:{task_id}'


def request_cancel(redis_url: str, task_id: str) -> None:
    """
    Asks the run to stop: a queued run is then discarded when a worker picks
    it up, and a running one is stopped where it is by its worker's
    CancelWatch. Also tells anyone following the run's live progress, at
    once, rather than when the worker gets to it.
    """
    client: redis.Redis = redis.Redis.from_url(redis_url)
    client.set(_cancel_key(task_id), '1', ex=_CANCEL_TTL_SECONDS)
    publish_progress(redis_url, task_id, {'type': 'cancelled'})


def cancel_requested(client: redis.Redis, task_id: str) -> bool:
    """Whether the run was asked to stop, on a client the caller keeps (a watcher asks every second)."""
    return bool(client.exists(_cancel_key(task_id)))


def is_cancelled(redis_url: str, task_id: str) -> bool:
    """Whether the run was asked to stop - for a one-off check."""
    return cancel_requested(redis.Redis.from_url(redis_url), task_id)
