from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from backend.modules.runs.models import RunKind
from common.task_names import TaskName

ResultRows = List[Dict[str, Any]]


def _experiment_results(task_result: Dict[str, Any]) -> Optional[ResultRows]:
    return task_result.get('results')


def _experiment_summary(rows: ResultRows) -> str:
    return ' · '.join(
        f"{row['evaluation']}: {row['accuracy_mean'] * 100:.1f}% ± {row['accuracy_std'] * 100:.1f}%" for row in rows
    )


def _benchmark_results(task_result: Dict[str, Any]) -> Optional[ResultRows]:
    return task_result.get('combinations')


def _benchmark_summary(rows: ResultRows) -> str:
    parts: List[str] = []
    for combo in rows:
        label: str = f"{combo['dataset_name']}/{combo['model_name']}"
        if combo.get('error') or combo.get('accuracy_mean') is None:
            parts.append(f'{label}: error')
        else:
            parts.append(f"{label}: {combo['accuracy_mean'] * 100:.1f}% ± {(combo.get('accuracy_std') or 0) * 100:.1f}%")
    return ' · '.join(parts)


@dataclass(frozen=True)
class RunKindSpec:
    kind: RunKind
    task_name: str
    # Checks a config of this kind with the engine, without running it.
    validate_task_name: str
    # Pulls what's stored as Run.results out of the task's return value.
    extract_results: Callable[[Dict[str, Any]], Optional[ResultRows]]
    # One-line summary of the results for history lists.
    summarize: Callable[[ResultRows], str]


# Everything kind-specific about runs lives here: adding a new kind of run is
# one entry in this table plus its worker tasks (the run, in
# TRACKED_RUN_TASKS, and its config check). How a run is stopped is not
# kind-specific: every tracked task is cancellable, queued or running (see
# workers/shared/cancel_watch.py).
RUN_KINDS: Dict[RunKind, RunKindSpec] = {
    RunKind.EXPERIMENT: RunKindSpec(
        kind=RunKind.EXPERIMENT,
        task_name=TaskName.RUN_EXPERIMENT,
        validate_task_name=TaskName.VALIDATE_EXPERIMENT,
        extract_results=_experiment_results,
        summarize=_experiment_summary,
    ),
    RunKind.BENCHMARK: RunKindSpec(
        kind=RunKind.BENCHMARK,
        task_name=TaskName.RUN_BENCHMARK,
        validate_task_name=TaskName.VALIDATE_BENCHMARK,
        extract_results=_benchmark_results,
        summarize=_benchmark_summary,
    ),
}


def spec_for(kind: str) -> RunKindSpec:
    return RUN_KINDS[RunKind(kind)]
