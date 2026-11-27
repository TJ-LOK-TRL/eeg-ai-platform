from __future__ import annotations

from typing import Iterator, List

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.core.errors import ConflictError, NotFoundError
from backend.models import Base
from backend.modules.auth.models import User
from backend.modules.runs import service as run_service
from backend.modules.runs.models import Run, RunKind, RunStatus
from backend.modules.runs.service import RunService
from backend.modules.runs.validation import RunConfigValidator
from backend.modules.tasks.service import TaskService


class FakeTasks(TaskService):
    """Records what RunService asks of Celery, without one."""

    def __init__(self) -> None:
        self.revoked: List[str] = []

    def revoke(self, task_id: str) -> None:
        self.revoked.append(task_id)


class Fixture:
    def __init__(self, db: Session, tasks: FakeTasks, cancel_requests: List[str]) -> None:
        self.db: Session = db
        self.tasks: FakeTasks = tasks
        self.cancel_requests: List[str] = cancel_requests
        self.owner: User = self._user('owner')
        self.other: User = self._user('other')
        self.service: RunService = RunService(db, tasks, RunConfigValidator(tasks, 1.0), 'redis://unused')

    def _user(self, name: str) -> User:
        user: User = User(username=name, password_hash='-')
        self.db.add(user)
        self.db.commit()
        return user

    def run(self, kind: RunKind, status: RunStatus) -> Run:
        run: Run = Run(owner_id=self.owner.id, task_id=f'{kind.value}-{status.value}', kind=kind.value, name='run', status=status.value)
        self.db.add(run)
        self.db.commit()
        return run


@pytest.fixture
def fx(monkeypatch: pytest.MonkeyPatch) -> Iterator[Fixture]:
    engine: Engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    cancel_requests: List[str] = []
    monkeypatch.setattr(run_service, 'request_cancel', lambda redis_url, task_id: cancel_requests.append(task_id))
    with sessionmaker(bind=engine)() as db:
        yield Fixture(db, FakeTasks(), cancel_requests)
    engine.dispose()


@pytest.mark.parametrize('kind', list(RunKind))
def test_a_running_run_of_any_kind_can_be_cancelled(fx: Fixture, kind: RunKind) -> None:
    run: Run = fx.run(kind, RunStatus.RUNNING)
    cancelled: Run = fx.service.cancel(fx.owner, run.id)
    assert cancelled.status == RunStatus.CANCELLED.value
    assert cancelled.finished_at is not None
    assert fx.cancel_requests == [run.task_id]
    # Its worker stops it through the flag; a revoke can't reach a running task.
    assert fx.tasks.revoked == []


@pytest.mark.parametrize('kind', list(RunKind))
def test_a_queued_run_of_any_kind_is_also_dropped_from_the_queue(fx: Fixture, kind: RunKind) -> None:
    run: Run = fx.run(kind, RunStatus.QUEUED)
    assert fx.service.cancel(fx.owner, run.id).status == RunStatus.CANCELLED.value
    assert fx.cancel_requests == [run.task_id]
    assert fx.tasks.revoked == [run.task_id]


@pytest.mark.parametrize('status', [RunStatus.DONE, RunStatus.ERROR, RunStatus.CANCELLED, RunStatus.INTERRUPTED])
def test_a_finished_run_cannot_be_cancelled(fx: Fixture, status: RunStatus) -> None:
    run: Run = fx.run(RunKind.BENCHMARK, status)
    with pytest.raises(ConflictError):
        fx.service.cancel(fx.owner, run.id)
    fx.db.refresh(run)
    assert run.status == status.value
    assert fx.cancel_requests == []


def test_another_users_run_cannot_be_cancelled(fx: Fixture) -> None:
    run: Run = fx.run(RunKind.EXPERIMENT, RunStatus.RUNNING)
    with pytest.raises(NotFoundError):
        fx.service.cancel(fx.other, run.id)
    assert fx.cancel_requests == []
