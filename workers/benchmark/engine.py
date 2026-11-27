from __future__ import annotations

import math
from typing import Any, Dict

from src.benchmark.runner import BenchmarkRunner
from src.benchmark.yaml_loader import BenchmarkYamlLoader, validate_benchmark_config

from common.training_progress import publish_progress
from workers.benchmark.progress import BenchmarkProgressCallback
from workers.shared.config import settings


def _safe_float(value: float) -> Any:
    """
    A failed combination's accuracy is nan - JSON has no NaN literal, and a
    strict JS JSON.parse() (the frontend's) chokes on the bare `NaN` token
    Python's own permissive json module would otherwise happily write (same
    reasoning as progress.py's own _safe_float, for the live events).
    """
    return None if math.isnan(value) else value


def validate_benchmark(yaml_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    The engine's own check of a benchmark config: every issue with its YAML
    path, without loading data or building models. Problems in the config
    are in the report; this only raises if the engine itself breaks.
    """
    return validate_benchmark_config(yaml_config).to_dict()


def run_benchmark(yaml_config: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """
    Load the benchmark YAML (name, evaluation, datasets with their
    preprocessing, models as raw specs) and actually run it - the one place the site hands off to the
    engine's own BenchmarkRunner, same as workers/experiment/engine.py does
    for a single Experiment run.

    A BenchmarkProgressCallback is attached to the built BenchmarkConfig
    before running, so every dataset/combination reports over Redis without
    any change to the engine itself - BenchmarkConfig.callbacks is a plain
    mutable dataclass field, the same non-invasive splice point
    TrainerConfig.callbacks already is for Experiment.
    """
    # BenchmarkRunner.run() spends its first stretch resolving the registry
    # and validating the YAML, all before the first dataset_start event -
    # with no progress event in that window, the popup just says
    # "connecting..." for however long that takes. Same reasoning as
    # run_experiment's own 'loading' event.
    publish_progress(settings.celery_broker_url, task_id, {'type': 'loading'})

    # load() validates first and raises with every error at once.
    config = BenchmarkYamlLoader.load(yaml_config)
    config.callbacks = [BenchmarkProgressCallback(task_id=task_id)]

    try:
        result = BenchmarkRunner(config).run()
    except Exception as exc:
        publish_progress(settings.celery_broker_url, task_id, {'type': 'error', 'message': str(exc)})
        raise

    # Trimmed to what the results table actually shows - a benchmark's
    # per-combination predictions (to_dict()'s per_subject_results) can be
    # sizable across many trials, and multiplied by however many
    # dataset x model x seed combinations this run has, that's real payload
    # weight for data nothing here displays.
    combinations = [
        {
            'dataset_name': combo.dataset_name,
            'model_name': combo.model_name,
            'eval_method': combo.eval_method,
            'seed': combo.seed,
            'error': combo.error,
            'accuracy_mean': _safe_float(combo.accuracy_mean),
            'accuracy_std': _safe_float(combo.accuracy_std),
        }
        for combo in result.combinations
    ]
    publish_progress(settings.celery_broker_url, task_id, {'type': 'done'})
    return {'combinations': combinations}
