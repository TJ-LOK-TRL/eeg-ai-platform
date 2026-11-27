from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.trainer import catalog


@celery_app.task(name=TaskName.TRAINER_CATALOG, bind=True)
def get_trainer_catalog(self: Task) -> Dict[str, Any]:
    return catalog.trainer_catalog()
