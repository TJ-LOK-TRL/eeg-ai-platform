from __future__ import annotations

from typing import FrozenSet

# Single source of truth for every Celery task name. The backend (producer,
# send_task) and the workers (consumer, @celery_app.task) live in different
# Docker images and never import each other, so a name typed as a string on
# both sides could silently drift apart - a typo would only surface as a task
# that never runs. Both sides import these constants instead.


class TaskName:
    # Catalogs (read-only engine introspection, cheap, CPU queue)
    BLOCK_CATALOG: str = 'workers.fragment.tasks.get_block_catalog'
    PREPROCESSING_CATALOG: str = 'workers.preprocessing.tasks.get_preprocessing_catalog'
    EVALUATION_CATALOG: str = 'workers.evaluation.tasks.get_evaluation_catalog'
    TRAINER_CATALOG: str = 'workers.trainer.tasks.get_trainer_catalog'
    DATASET_CATALOG: str = 'workers.datasets.tasks.get_dataset_catalog'
    CLASSICAL_CATALOG: str = 'workers.experiment.tasks.get_classical_catalog'

    # Fragment (model editor) tools
    VALIDATE_FRAGMENT: str = 'workers.fragment.tasks.validate_fragment'
    BUILD_FRAGMENT: str = 'workers.fragment.tasks.build_fragment'
    SHAPE_TRACE_FRAGMENT: str = 'workers.fragment.tasks.shape_trace_fragment'

    # Dataset analysis
    DATASET_ANALYSIS: str = 'workers.datasets.tasks.get_dataset_analysis'
    DATASET_TOPOMAP_GRID: str = 'workers.datasets.tasks.get_dataset_topomap_grid'

    # Run config checks: the engine's own validation, no data, no GPU (CPU queue)
    VALIDATE_EXPERIMENT: str = 'workers.experiment.tasks.validate_experiment'
    VALIDATE_BENCHMARK: str = 'workers.benchmark.tasks.validate_benchmark'

    # An experiment written out as plain Python that runs without the site (CPU queue,
    # some seconds: it builds the experiment twice, see workers/export/engine.py)
    EXPORT_EXPERIMENT: str = 'workers.export.tasks.export_experiment'

    # Long-running runs (GPU queue) - tracked as Run records, see
    # common/run_events.py
    RUN_EXPERIMENT: str = 'workers.experiment.tasks.run_experiment'
    RUN_BENCHMARK: str = 'workers.benchmark.tasks.run_benchmark'


# Tasks whose lifecycle (started / succeeded / failed / cancelled + liveness
# heartbeat) is reported back to the backend as run events.
TRACKED_RUN_TASKS: FrozenSet[str] = frozenset({TaskName.RUN_EXPERIMENT, TaskName.RUN_BENCHMARK})
