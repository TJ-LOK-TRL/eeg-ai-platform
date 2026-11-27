from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.experiment import catalog, engine
from workers.shared.run_lifecycle import RunTask


@celery_app.task(name=TaskName.CLASSICAL_CATALOG, bind=True)
def get_classical_catalog(self: Task) -> Dict[str, Any]:
    return catalog.classical_catalog()


@celery_app.task(name=TaskName.VALIDATE_EXPERIMENT, bind=True)
def validate_experiment(self: Task, yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    return engine.validate_experiment(yaml_config)


@celery_app.task(name=TaskName.RUN_EXPERIMENT, bind=True, base=RunTask)
def run_experiment(self: Task, yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    return engine.run_experiment(yaml_config, task_id=self.request.id)
