from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.benchmark import engine
from workers.celery_app import celery_app
from workers.shared.run_lifecycle import RunTask


@celery_app.task(name=TaskName.VALIDATE_BENCHMARK, bind=True)
def validate_benchmark(self: Task, yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    return engine.validate_benchmark(yaml_config)


@celery_app.task(name=TaskName.RUN_BENCHMARK, bind=True, base=RunTask)
def run_benchmark(self: Task, yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    return engine.run_benchmark(yaml_config, task_id=self.request.id)
