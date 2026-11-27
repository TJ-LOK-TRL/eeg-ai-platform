from datetime import datetime
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.db import Base
from backend.modules.access.ownership import OwnedMixin


class RunKind(str, Enum):
    EXPERIMENT = 'experiment'
    BENCHMARK = 'benchmark'


class RunStatus(str, Enum):
    QUEUED = 'queued'            # accepted, waiting for a worker
    RUNNING = 'running'          # a worker started it and is heartbeating
    DONE = 'done'
    ERROR = 'error'
    CANCELLED = 'cancelled'
    INTERRUPTED = 'interrupted'  # its worker died mid-run (heartbeat lost)


TERMINAL_STATUSES: FrozenSet[RunStatus] = frozenset({
    RunStatus.DONE, RunStatus.ERROR, RunStatus.CANCELLED, RunStatus.INTERRUPTED,
})


class Run(OwnedMixin, Base):
    """One execution of an experiment or a benchmark on the training queue."""

    __tablename__ = 'runs'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    kind: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, index=True, default=RunStatus.QUEUED.value)
    # What it was launched from, if saved. SET NULL (not CASCADE): deleting
    # the experiment/benchmark never takes its run history down with it - the
    # frontend reads null as "source no longer exists" and hides its link.
    experiment_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey('experiment_models.id', ondelete='SET NULL'), nullable=True,
    )
    benchmark_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey('benchmark_configs.id', ondelete='SET NULL'), nullable=True,
    )
    # What ran, kept with the run so that editing or deleting its experiment or
    # benchmark later never changes it: the spec the worker received, and for an
    # experiment the canvas graph it was compiled from ({'nodes', 'edges'}, as an
    # experiment saves them). Null for runs started before they were kept.
    yaml_config: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    graph: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    results: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
