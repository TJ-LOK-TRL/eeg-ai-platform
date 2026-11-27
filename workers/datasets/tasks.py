from __future__ import annotations

from typing import Any, Dict, List, Optional

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.datasets import analysis, catalog


@celery_app.task(name=TaskName.DATASET_CATALOG, bind=True)
def get_dataset_catalog(self: Task) -> List[Dict[str, Any]]:
    return catalog.dataset_catalog()


@celery_app.task(name=TaskName.DATASET_ANALYSIS, bind=True)
def get_dataset_analysis(
    self: Task,
    name: str,
    subjects: Optional[List[int]] = None,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    return analysis.dataset_analysis(name, subjects=subjects, force_refresh=force_refresh)


@celery_app.task(name=TaskName.DATASET_TOPOMAP_GRID, bind=True)
def get_dataset_topomap_grid(
    self: Task,
    name: str,
    subjects: List[int],
    times: List[float],
    class_name: Optional[str] = None,
) -> Dict[str, Any]:
    return analysis.topomap_grid(name, subjects, times, class_name)
