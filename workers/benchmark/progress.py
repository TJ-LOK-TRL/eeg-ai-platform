from __future__ import annotations

import math
from typing import Any, ClassVar, Dict, Optional

from src.benchmark.callbacks import BenchmarkCallback
from src.benchmark.config import BenchmarkConfig
from src.benchmark.results import CombinationResult

from common.training_progress import publish_progress
from workers.shared.config import settings


def _safe_float(value: float) -> Optional[float]:
    """
    A failed combination's accuracy is nan - JSON has no NaN literal, and
    unlike Python's own permissive json module, a strict JS JSON.parse()
    (the frontend's) chokes on a literal `NaN` token in the payload.
    """
    return None if math.isnan(value) else float(value)


class BenchmarkProgressCallback(BenchmarkCallback):
    """
    Site-side observer that publishes each BenchmarkRunner lifecycle event
    over Redis so the backend can relay it to a WebSocket-connected browser
    in real time - same non-invasive pattern as
    workers/experiment/progress.py's ProgressCallback, just against
    BenchmarkCallback's six hooks (see src/benchmark/callbacks.py) instead
    of Trainer's per-epoch one.

    Always invoked in the main process, even for a parallel (parallel:) run
    - see callbacks.py's own module docstring on why combination events
    relayed from joblib worker processes are safe to rely on here unchanged.
    """

    name: ClassVar[str] = 'site_progress'

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id

    def _publish(self, payload: Dict[str, Any]) -> None:
        publish_progress(settings.celery_broker_url, self.task_id, payload)

    def on_benchmark_start(self, config: BenchmarkConfig) -> None:
        self._publish({'type': 'benchmark_start', 'total': config.n_total_runs()})

    def on_dataset_start(self, dataset_name: str) -> None:
        self._publish({'type': 'dataset_start', 'dataset': dataset_name})

    def on_combination_start(self, dataset_name: str, model_name: str, seed: int) -> None:
        self._publish({
            'type': 'combination_start',
            'dataset': dataset_name,
            'model': model_name,
            'seed': seed,
        })

    def on_combination_end(self, result: CombinationResult) -> None:
        self._publish({
            'type': 'combination_end',
            'dataset': result.dataset_name,
            'model': result.model_name,
            'seed': result.seed,
            'failed': result.failed,
            'error': result.error,
            'accuracy_mean': _safe_float(result.accuracy_mean),
            'accuracy_std': _safe_float(result.accuracy_std),
        })

    def on_dataset_end(self, dataset_name: str) -> None:
        self._publish({'type': 'dataset_end', 'dataset': dataset_name})

    # 'done' is published by engine.py itself, after BenchmarkRunner.run()
    # actually returns - not from on_benchmark_end - so it can carry the
    # final summary payload in one place rather than splitting it across
    # this callback and the task function.
