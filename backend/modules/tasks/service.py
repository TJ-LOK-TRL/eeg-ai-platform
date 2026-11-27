from typing import Any, Optional, Sequence
from uuid import uuid4

import redis
from celery import Celery
from celery.exceptions import TimeoutError as CeleryTimeoutError
from celery.result import AsyncResult

from backend.core.errors import NotFoundError, ServiceUnavailableError
from backend.modules.auth.models import User
from backend.modules.tasks.schemas import TaskAccepted, TaskStatus


def _owner_key(task_id: str) -> str:
    return f'task-owner:{task_id}'


class TaskService:
    """
    The backend's only way to start a Celery task and to read one back.

    Every dispatched task is recorded as belonging to the user who started
    it, and its status/result is only ever reported to that user - task ids
    are not bearer tokens. The record lives as long as Celery keeps the
    result, so an unknown/expired id is a 404 rather than Celery's
    misleading eternal 'PENDING'.
    """

    def __init__(self, celery: Celery, redis_client: redis.Redis, result_ttl_seconds: int) -> None:
        self._celery: Celery = celery
        self._redis: redis.Redis = redis_client
        self._ttl: int = result_ttl_seconds

    def dispatch(self, user: User, task_name: str, args: Sequence[Any] = (), task_id: Optional[str] = None) -> TaskAccepted:
        task_id = task_id or str(uuid4())
        # Recorded before sending, so a poll can never race ahead of it.
        self._redis.set(_owner_key(task_id), str(user.id), ex=self._ttl)
        self._celery.send_task(task_name, args=list(args), task_id=task_id)
        return TaskAccepted(task_id=task_id)

    def call(self, task_name: str, args: Sequence[Any], timeout_seconds: float) -> Any:
        """
        Runs a short task and waits for its result, for a request that needs
        the answer before it can respond (e.g. validating a config). Nobody
        polls it afterwards, so it isn't owned and its result is dropped.
        """
        # A worker that only gets to it after the deadline discards it - by
        # then nobody is waiting for the answer.
        result: AsyncResult = self._celery.send_task(task_name, args=list(args), expires=timeout_seconds)
        try:
            return result.get(timeout=timeout_seconds)
        except CeleryTimeoutError as exc:
            raise ServiceUnavailableError(f'No worker answered within {timeout_seconds:g} s.') from exc
        except Exception as exc:
            # The task itself raised - a worker problem, not the caller's.
            raise ServiceUnavailableError(f'The worker failed: {exc}') from exc
        finally:
            result.forget()

    def status(self, user: User, task_id: str) -> TaskStatus:
        if self._redis.get(_owner_key(task_id)) != str(user.id):
            raise NotFoundError(f'Task {task_id} not found.')
        result: AsyncResult = self._celery.AsyncResult(task_id)
        if not result.ready():
            return TaskStatus(task_id=task_id, status=result.status)
        if result.successful():
            return TaskStatus(task_id=task_id, status=result.status, result=result.result)
        return TaskStatus(task_id=task_id, status=result.status, error=str(result.result), traceback=result.traceback)

    def revoke(self, task_id: str) -> None:
        """Drops a task that hasn't started yet (never kills a running one)."""
        self._celery.control.revoke(task_id)
