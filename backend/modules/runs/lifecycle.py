from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Callable, Optional

from sqlalchemy.orm import Session

from backend.modules.runs.kinds import spec_for
from backend.modules.runs.models import TERMINAL_STATUSES, Run, RunStatus
from backend.modules.runs.repository import RunRepository
from common.run_events import RunEvent

logger: logging.Logger = logging.getLogger(__name__)

_INTERRUPTED_MESSAGE: str = 'The worker running this stopped responding (crash, restart or out of memory).'


class RunLifecycle:
    """
    The system side of a run's state machine: the only code that moves a run
    between states in response to what workers report (events) or stop
    reporting (lost heartbeat). User actions - start, cancel - are in
    service.py.

        queued ──started──▶ running ──succeeded──▶ done
          │                   ├──────failed──────▶ error
          │                   ├──heartbeat lost──▶ interrupted
          └───────────────────┴──cancel (user)───▶ cancelled

    Events are applied idempotently and tolerate arriving late: a terminal
    state is final, except that an outcome actually reported by the worker
    overrides an 'interrupted' that was only inferred from silence.
    """

    def __init__(self, db: Session) -> None:
        self._db: Session = db
        self._runs: RunRepository = RunRepository(db)

    def apply(self, event: RunEvent) -> None:
        run: Optional[Run] = self._runs.get_by_task_id(event.task_id)
        if run is None:
            # Deleted from history while still running - nothing to update.
            logger.info('Ignoring %s event for unknown run task %s', event.type, event.task_id)
            return
        at: datetime = datetime.fromisoformat(event.at)
        status: RunStatus = RunStatus(run.status)

        if event.type == 'started':
            if status is RunStatus.QUEUED:
                run.status = RunStatus.RUNNING.value
                run.started_at = at
        elif self._accepts_outcome(status):
            if event.type == 'succeeded':
                run.status = RunStatus.DONE.value
                run.results = spec_for(run.kind).extract_results(event.payload)
                run.error_message = None
            elif event.type == 'failed':
                run.status = RunStatus.ERROR.value
                run.error_message = str(event.payload.get('error') or 'Run failed')
            elif event.type == 'cancelled':
                run.status = RunStatus.CANCELLED.value
            run.finished_at = at
        self._db.commit()

    def interrupt_dead_runs(self, is_alive: Callable[[str], bool]) -> int:
        """Marks every running run whose worker stopped heartbeating as interrupted."""
        interrupted: int = 0
        for run in self._runs.list_with_status(RunStatus.RUNNING):
            if is_alive(run.task_id):
                continue
            run.status = RunStatus.INTERRUPTED.value
            run.error_message = _INTERRUPTED_MESSAGE
            run.finished_at = datetime.now(timezone.utc)
            interrupted += 1
            logger.warning('Run %s (task %s) lost its worker - marked interrupted', run.id, run.task_id)
        self._db.commit()
        return interrupted

    @staticmethod
    def _accepts_outcome(status: RunStatus) -> bool:
        return status not in TERMINAL_STATUSES or status is RunStatus.INTERRUPTED
