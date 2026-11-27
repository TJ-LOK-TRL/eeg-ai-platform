from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.evaluation import catalog


@celery_app.task(name=TaskName.EVALUATION_CATALOG, bind=True)
def get_evaluation_catalog(self: Task) -> Dict[str, Any]:
    return catalog.evaluation_catalog()
