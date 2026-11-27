from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import pytest
from celery import Celery, Task, states
from celery.result import EagerResult

from common.run_events import RunEvent
from common.task_names import TaskName
from workers.shared import run_lifecycle
from workers.shared.run_lifecycle import RunTask

# A tracked run task end to end inside one process: RunTask's cancel watch
# and the lifecycle events Celery's signals report, with Redis, the
# heartbeat and the event stream replaced by fakes. Applied eagerly, so the
# task runs in this (main) thread, as under the worker's --pool=solo.

# RunTask reads the cancel flag every POLL_SECONDS (1 s); this bounds the stop.
PROMPT: float = 5.0
LONG: float = 60.0


class FakeRedis:
    def close(self) -> None:
        pass


class FakeHeartbeat:
    started: Set[str] = set()
    stopped: Set[str] = set()

    def __init__(self, redis_url: str, task_id: str) -> None:
        self._task_id: str = task_id

    def start(self) -> None:
        FakeHeartbeat.started.add(self._task_id)

    def stop(self) -> None:
        FakeHeartbeat.stopped.add(self._task_id)


class World:
    """What the task sees of Redis: cancel flags (by when they are set) and the events it publishes."""

    def __init__(self) -> None:
        self.cancel_at: Dict[str, float] = {}
        self.events: List[RunEvent] = []

    def cancel(self, task_id: str, after: float = 0.0) -> None:
        self.cancel_at[task_id] = time.monotonic() + after

    def is_cancelled(self, task_id: str) -> bool:
        at: Optional[float] = self.cancel_at.get(task_id)
        return at is not None and time.monotonic() >= at

    def event_types(self, task_id: str) -> List[str]:
        return [event.type for event in self.events if event.task_id == task_id]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    w: World = World()
    FakeHeartbeat.started, FakeHeartbeat.stopped = set(), set()
    monkeypatch.setattr(run_lifecycle, 'redis', SimpleNamespace(Redis=SimpleNamespace(from_url=lambda url: FakeRedis())))
    monkeypatch.setattr(run_lifecycle, 'cancel_requested', lambda client, task_id: w.is_cancelled(task_id))
    monkeypatch.setattr(run_lifecycle, 'is_cancelled', lambda url, task_id: w.is_cancelled(task_id))
    monkeypatch.setattr(run_lifecycle, 'publish_run_event', lambda url, event: w.events.append(event))
    monkeypatch.setattr(run_lifecycle, 'Heartbeat', FakeHeartbeat)
    # This module stands for the engine: its code is what a run computes.
    monkeypatch.setattr(run_lifecycle, '_is_engine_module', lambda name: name == __name__)
    yield w


app: Celery = Celery('test_run_task', broker='memory://', backend='cache+memory://')
# What each run did: 'started', then 'finished' if it ran to its end.
trace: Dict[str, List[str]] = {}
# Threads a run started for part of its work, as the engine's parallel benchmark does.
side_threads: Dict[str, threading.Thread] = {}


def spin(seconds: float) -> None:
    end: float = time.monotonic() + seconds
    while time.monotonic() < end:
        pass


@app.task(name=TaskName.RUN_BENCHMARK, bind=True, base=RunTask)
def run(self: Task, seconds: float, outcome: str) -> Dict[str, Any]:
    steps: List[str] = trace.setdefault(self.request.id, [])
    steps.append('started')
    if outcome == 'side_thread':
        side: threading.Thread = threading.Thread(target=spin, args=(3.0,))
        side_threads[self.request.id] = side
        side.start()
    spin(seconds)
    if outcome == 'fail':
        raise ValueError('the engine failed')
    steps.append('finished')
    return {'combinations': [{'accuracy_mean': 0.5}]}


def apply(task_id: str, seconds: float, outcome: str = 'succeed') -> Tuple[EagerResult, float]:
    start: float = time.monotonic()
    result: EagerResult = run.apply(args=[seconds, outcome], task_id=task_id)
    return result, time.monotonic() - start


def test_a_run_that_is_not_cancelled_reports_its_result(world: World) -> None:
    result, _ = apply('t-done', 0.3)
    assert result.state == states.SUCCESS
    assert result.result == {'combinations': [{'accuracy_mean': 0.5}]}
    assert trace['t-done'] == ['started', 'finished']
    assert world.event_types('t-done') == ['started', 'succeeded']
    assert world.events[-1].payload == {'combinations': [{'accuracy_mean': 0.5}]}
    assert FakeHeartbeat.started == FakeHeartbeat.stopped == {'t-done'}


def test_a_running_run_that_is_cancelled_stops_and_reports_cancelled(world: World) -> None:
    world.cancel('t-cancel', after=0.5)
    result, elapsed = apply('t-cancel', LONG)
    assert elapsed < PROMPT
    assert result.state == states.IGNORED
    assert trace['t-cancel'] == ['started']
    assert world.event_types('t-cancel') == ['started', 'cancelled']
    assert FakeHeartbeat.stopped == {'t-cancel'}


def test_a_run_cancelled_while_queued_never_starts(world: World) -> None:
    world.cancel('t-queued')
    result, _ = apply('t-queued', LONG)
    assert result.state == states.IGNORED
    assert 't-queued' not in trace
    assert world.event_types('t-queued') == ['cancelled']
    assert FakeHeartbeat.started == set()


def test_a_failing_run_reports_its_error(world: World) -> None:
    result, _ = apply('t-fail', 0.1, outcome='fail')
    assert result.state == states.FAILURE
    assert world.event_types('t-fail') == ['started', 'failed']
    assert world.events[-1].payload == {'error': 'the engine failed'}


def test_the_worker_runs_the_next_run_normally_after_a_cancel(world: World) -> None:
    world.cancel('t-first', after=0.3)
    first, _ = apply('t-first', LONG)
    second, _ = apply('t-second', 0.3)
    assert first.state == states.IGNORED
    assert second.state == states.SUCCESS
    assert world.event_types('t-second') == ['started', 'succeeded']


def test_a_cancelled_run_ends_only_once_its_own_threads_have(world: World) -> None:
    world.cancel('t-side', after=0.3)
    result, elapsed = apply('t-side', LONG, outcome='side_thread')
    assert result.state == states.IGNORED
    assert not side_threads['t-side'].is_alive()
    assert 3.0 <= elapsed < 3.0 + PROMPT
    assert world.event_types('t-side') == ['started', 'cancelled']
