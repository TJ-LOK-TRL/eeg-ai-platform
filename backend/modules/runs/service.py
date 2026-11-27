from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import List, Optional, Union
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.core.errors import ConflictError, NotFoundError, ServiceUnavailableError
from backend.modules.auth.models import User
from backend.modules.benchmarks.models import BenchmarkConfigRecord
from backend.modules.documents.repository import OwnedRepository
from backend.modules.experiments.models import ExperimentRecord
from backend.modules.runs.kinds import RunKindSpec, spec_for
from backend.modules.runs.models import TERMINAL_STATUSES, Run, RunKind, RunStatus
from backend.modules.runs.repository import RunRepository
from backend.modules.runs.schemas import RunConfig, RunDetail, RunGraph, RunStarted, RunSummary, StartBenchmarkRun, StartExperimentRun
from backend.modules.runs.validation import RunConfigValidator
from backend.modules.tasks.service import TaskService
from common.run_cancel import request_cancel

logger: logging.Logger = logging.getLogger(__name__)


class RunService:
    """What a user can do with runs: start, list, inspect, cancel, delete."""

    def __init__(self, db: Session, tasks: TaskService, validator: RunConfigValidator, redis_url: str) -> None:
        self._db: Session = db
        self._tasks: TaskService = tasks
        self._validator: RunConfigValidator = validator
        self._redis_url: str = redis_url
        self._runs: RunRepository = RunRepository(db)

    def start(self, user: User, req: Union[StartExperimentRun, StartBenchmarkRun]) -> RunStarted:
        """Raises InvalidConfigError, before anything is recorded or queued, for a config with errors."""
        spec: RunKindSpec = spec_for(req.kind)
        try:
            self._validator.require_valid(spec.kind, req.yaml_config)
        except ServiceUnavailableError as exc:
            # This check is for fast, complete feedback; the worker validates
            # the config again before doing any work, so a busy CPU worker
            # must not stop runs from starting.
            logger.warning('Starting a %s run without checking its config first: %s', spec.kind.value, exc.message)

        run: Run = Run(
            owner_id=user.id,
            # Generated up front so the run row exists (status 'queued')
            # before the task does - a worker's first event can never arrive
            # for a run the database doesn't know about yet.
            task_id=str(uuid4()),
            kind=spec.kind.value,
            name=req.name,
            status=RunStatus.QUEUED.value,
            yaml_config=req.yaml_config,
            graph=req.graph.model_dump() if isinstance(req, StartExperimentRun) and req.graph is not None else None,
        )
        if isinstance(req, StartExperimentRun) and req.experiment_id is not None:
            # Only link a source the user can actually see.
            run.experiment_id = OwnedRepository(self._db, ExperimentRecord, 'Experiment').get_visible(user, req.experiment_id).id
        if isinstance(req, StartBenchmarkRun) and req.benchmark_id is not None:
            run.benchmark_id = OwnedRepository(self._db, BenchmarkConfigRecord, 'Benchmark').get_visible(user, req.benchmark_id).id
        self._runs.add(run)
        self._db.commit()

        try:
            self._tasks.dispatch(user, spec.task_name, [req.yaml_config], task_id=run.task_id)
        except Exception as exc:
            run.status = RunStatus.ERROR.value
            run.error_message = f'Could not queue the run: {exc}'
            run.finished_at = datetime.now(timezone.utc)
            self._db.commit()
            raise
        return RunStarted(run_id=run.id, task_id=run.task_id)

    def list(self, user: User, kind: Optional[RunKind] = None) -> List[Run]:
        return self._runs.list_visible(user, Run.created_at.desc(), where=(Run.kind == kind.value) if kind else None)

    def get(self, user: User, run_id: int) -> Run:
        return self._runs.get_visible(user, run_id)

    def config(self, user: User, run_id: int) -> RunConfig:
        """What the run ran; NotFoundError for a run started before that was kept."""
        run: Run = self._runs.get_visible(user, run_id)
        if run.yaml_config is None:
            raise NotFoundError(f'Run {run_id} was started before runs kept their configuration.')
        return RunConfig(id=run.id, kind=RunKind(run.kind), name=run.name, yaml_config=run.yaml_config,
                         graph=RunGraph(**run.graph) if run.graph is not None else None)

    def delete(self, user: User, run_id: int) -> None:
        self._runs.delete(self._runs.get_editable(user, run_id))
        self._db.commit()

    def cancel(self, user: User, run_id: int) -> Run:
        """
        Stops a run of any kind, queued or running: it is cancelled from now
        on, and never gets a result. The worker stops a running one within
        seconds (workers/shared/cancel_watch.py) and moves to the next.
        """
        run: Run = self._runs.get_editable(user, run_id)
        status: RunStatus = RunStatus(run.status)
        if status in TERMINAL_STATUSES:
            raise ConflictError(f'Run {run_id} has already finished.')
        # The flag is what a worker acts on, whether the run is still queued
        # (a worker that picks it up discards it) or already running.
        request_cancel(self._redis_url, run.task_id)
        if status is RunStatus.QUEUED:
            # Never started - also drop it from the queue of the workers up now.
            self._tasks.revoke(run.task_id)
        run.status = RunStatus.CANCELLED.value
        run.finished_at = datetime.now(timezone.utc)
        self._db.commit()
        return run

    # ── presentation ──────────────────────────────────────────────────────

    @staticmethod
    def to_summary(run: Run) -> RunSummary:
        return RunSummary(
            id=run.id,
            task_id=run.task_id,
            kind=RunKind(run.kind),
            name=run.name,
            status=run.status,
            experiment_id=run.experiment_id,
            benchmark_id=run.benchmark_id,
            error_message=run.error_message,
            created_at=run.created_at,
            started_at=run.started_at,
            finished_at=run.finished_at,
            accuracy_summary=RunService._accuracy_summary(run),
            has_config=run.yaml_config is not None,
        )

    @staticmethod
    def to_detail(run: Run) -> RunDetail:
        return RunDetail(**RunService.to_summary(run).model_dump(), results=run.results)

    @staticmethod
    def _accuracy_summary(run: Run) -> Optional[str]:
        if not run.results:
            return None
        try:
            return spec_for(run.kind).summarize(run.results)
        except (KeyError, TypeError, ValueError) as exc:
            # A summary is a convenience - a result row in an unexpected
            # shape must never break listing the whole history.
            logger.warning('Could not summarize results of run %s: %r', run.id, exc)
            return None
