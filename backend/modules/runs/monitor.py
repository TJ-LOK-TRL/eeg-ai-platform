import redis

from backend.core.db import session_scope
from backend.core.redis_store import redis_client
from backend.modules.runs.lifecycle import RunLifecycle
from common.run_events import heartbeat_key


def sweep_dead_runs() -> int:
    """
    One pass of the run monitor (scheduled from main.py): every run the
    database still has as 'running' whose worker heartbeat has expired is
    marked interrupted - the worker died without being able to say so.
    """
    client: redis.Redis = redis_client()
    with session_scope() as db:
        return RunLifecycle(db).interrupt_dead_runs(lambda task_id: bool(client.exists(heartbeat_key(task_id))))
