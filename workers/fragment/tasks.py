from __future__ import annotations

from typing import Any, Dict

from celery import Task

from common.task_names import TaskName
from workers.celery_app import celery_app
from workers.fragment import catalog, engine
from workers.fragment.engine import Context, YamlConfig


@celery_app.task(name=TaskName.BLOCK_CATALOG, bind=True)
def get_block_catalog(self: Task) -> Dict[str, Any]:
    return catalog.block_catalog()


@celery_app.task(name=TaskName.VALIDATE_FRAGMENT, bind=True)
def validate_fragment(self: Task, yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    return engine.validate(yaml_config, context)


@celery_app.task(name=TaskName.BUILD_FRAGMENT, bind=True)
def build_fragment(self: Task, yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    return engine.build(yaml_config, context)


@celery_app.task(name=TaskName.SHAPE_TRACE_FRAGMENT, bind=True)
def shape_trace_fragment(self: Task, yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    return engine.shape_trace(yaml_config, context)
