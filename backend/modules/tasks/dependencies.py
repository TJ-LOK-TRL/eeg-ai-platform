from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.core.celery_client import celery_client
from backend.core.config import settings
from backend.core.redis_store import redis_client
from backend.modules.tasks.service import TaskService


@lru_cache(maxsize=1)
def get_task_service() -> TaskService:
    return TaskService(celery_client, redis_client(), settings.task_result_ttl_seconds)


TaskServiceDep = Annotated[TaskService, Depends(get_task_service)]
