from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.export import engine


@celery_app.task(name=TaskName.EXPORT_EXPERIMENT, bind=True)
def export_experiment(self: Task, yaml_config: Dict[str, Any], title: str) -> Dict[str, Any]:
    return engine.export_experiment(yaml_config, title)
