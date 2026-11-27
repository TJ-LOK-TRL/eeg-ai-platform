from __future__ import annotations

from typing import Dict

from common.task_names import TaskName

# Single source of truth for Celery task routing, imported by both
# workers/celery_app.py (the consumer side) and backend/core/celery_client.py
# (the producer side). Routing decisions are made by whoever calls
# send_task()/apply_async() - the producer - so this dict must be visible to
# both Celery app instances, not just the workers' one.
#
# run_experiment touches torch/CUDA (via the model it trains) - CUDA
# contexts don't survive fork(), which is exactly how the default 'prefork'
# pool spawns its worker children, so training must run on a separate
# worker process using a non-forking pool (--pool=solo or --pool=threads).
# Routing it to its own queue keeps it off the regular prefork worker
# entirely, so a long training run also can't starve catalog/shape-trace
# requests of a worker slot.
#
# run_benchmark has the exact same hazard whenever any 'arch:' (NN) model is
# in the mix - and unlike Experiment, that's true even for its sequential
# default (no 'parallel:' section): BenchmarkRunner then builds and trains
# each model directly on the calling process, no joblib subprocess involved
# at all, so CUDA gets initialized right there.
TASK_ROUTES: Dict[str, Dict[str, str]] = {
    TaskName.RUN_EXPERIMENT: {'queue': 'training'},
    TaskName.RUN_BENCHMARK: {'queue': 'training'},
}
