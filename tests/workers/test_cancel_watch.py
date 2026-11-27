from __future__ import annotations

import os
import signal
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

import pytest
from joblib import Parallel, delayed

from workers.shared import cancel_watch
from workers.shared.cancel_watch import CancelWatch, RunCancelled

# Short enough to keep the suite quick; how promptly a run stops is the poll
# interval plus whatever the interrupted code takes to unwind.
POLL: float = 0.1
# Generous bound on "stopped promptly", for a loaded machine.
PROMPT: float = 3.0
# How long a body runs when nothing stops it - far longer than PROMPT.
LONG: float = 60.0


class Flag:
    """A cancel flag a test sets, as the backend sets the one in Redis."""

    def __init__(self, after: Optional[float] = None) -> None:
        self._set_at: Optional[float] = time.monotonic() + after if after is not None else None
        self.reads: int = 0

    def set(self) -> None:
        self._set_at = time.monotonic()

    def __call__(self) -> bool:
        self.reads += 1
        return self._set_at is not None and time.monotonic() >= self._set_at


def spin(seconds: float) -> int:
    """Pure Python work, like an engine's own loops."""
    end: float = time.monotonic() + seconds
    count: int = 0
    while time.monotonic() < end:
        count += 1
    return count


def stopped_within(body: Callable[[], object], flag: Flag) -> float:
    """Runs body in a watch on flag; seconds from entering to RunCancelled (fails if body returned)."""
    start: float = time.monotonic()
    with pytest.raises(RunCancelled):
        with CancelWatch(flag, poll_seconds=POLL):
            body()
    return time.monotonic() - start


def test_a_run_that_is_not_cancelled_is_left_alone() -> None:
    result: List[int] = [1, 2, 3]
    flag: Flag = Flag()
    with CancelWatch(flag, poll_seconds=POLL):
        spin(0.5)
        returned: List[int] = result
    assert returned is result
    assert flag.reads >= 3  # entry, a few polls, exit
    assert not any(t.name == 'cancel-watch' and t.is_alive() for t in threading.enumerate())


def test_a_run_cancelled_while_queued_never_starts() -> None:
    started: List[bool] = []
    with pytest.raises(RunCancelled):
        with CancelWatch(Flag(after=0), poll_seconds=POLL):
            started.append(True)
    assert started == []


def test_python_code_is_stopped_where_it_is() -> None:
    assert stopped_within(lambda: spin(LONG), Flag(after=0.3)) < PROMPT


def deadlock() -> None:
    lock: threading.Lock = threading.Lock()
    lock.acquire()
    lock.acquire()


@pytest.mark.parametrize('wait', [
    lambda: time.sleep(LONG),
    lambda: threading.Event().wait(),
    deadlock,
], ids=['sleep', 'event', 'lock'])
def test_a_blocking_wait_is_woken(wait: Callable[[], object]) -> None:
    assert stopped_within(wait, Flag(after=0.3)) < PROMPT


def test_handling_failures_does_not_swallow_a_cancel() -> None:
    # The engine records a failed benchmark combination and moves on with
    # `except Exception` - a cancel must go through it.
    def keeps_going_after_failures() -> None:
        for _ in range(int(LONG / 0.05)):
            try:
                spin(0.05)
            except Exception:
                continue

    assert stopped_within(keeps_going_after_failures, Flag(after=0.3)) < PROMPT


def _pid_into(directory: str, seconds: float) -> None:
    Path(directory, str(os.getpid())).touch()
    spin(seconds)


def _is_running(pid: int) -> bool:
    try:
        state: str = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != 'Z'


def test_a_joblib_pool_is_stopped_with_its_worker_processes(tmp_path: Path) -> None:
    # Classical models compute in joblib (loky) worker processes while the
    # run's thread waits for them.
    flag: Flag = Flag(after=3.0)
    elapsed: float = stopped_within(lambda: Parallel(n_jobs=2)(delayed(_pid_into)(str(tmp_path), LONG) for _ in range(4)), flag)
    assert elapsed < 3.0 + PROMPT
    pids: List[int] = [int(p.name) for p in tmp_path.iterdir()]
    assert pids, 'the pool never started'
    deadline: float = time.monotonic() + PROMPT
    while any(_is_running(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(_is_running(pid) for pid in pids)


def test_a_run_in_another_thread_is_stopped_too() -> None:
    # A worker running tasks in threads (--pool=threads) rather than in its main thread.
    outcome: List[str] = []

    def run() -> None:
        try:
            with CancelWatch(Flag(after=0.3), poll_seconds=POLL):
                spin(LONG)
            outcome.append('finished')
        except RunCancelled:
            outcome.append('cancelled')

    thread: threading.Thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=PROMPT + 1.0)
    assert not thread.is_alive()
    assert outcome == ['cancelled']


def test_a_cancel_that_comes_as_the_run_finishes_drops_its_result() -> None:
    flag: Flag = Flag()
    with pytest.raises(RunCancelled):
        with CancelWatch(flag, poll_seconds=LONG):
            flag.set()  # after the last poll, before the result is handed back


def test_a_failure_of_a_cancelled_run_counts_as_cancelled() -> None:
    flag: Flag = Flag()
    with pytest.raises(RunCancelled) as raised:
        with CancelWatch(flag, poll_seconds=LONG):
            flag.set()
            raise ValueError('a side effect of being stopped')
    assert isinstance(raised.value.__context__, ValueError)


def test_a_failure_of_a_run_that_is_not_cancelled_is_kept() -> None:
    with pytest.raises(ValueError):
        with CancelWatch(Flag(), poll_seconds=POLL):
            raise ValueError('the engine failed')


def test_a_worker_shutting_down_is_not_turned_into_a_cancel() -> None:
    flag: Flag = Flag()
    with pytest.raises(SystemExit):
        with CancelWatch(flag, poll_seconds=LONG):
            flag.set()
            raise SystemExit(0)


def test_a_flag_that_cannot_be_read_is_not_a_cancel() -> None:
    def broken() -> bool:
        raise ConnectionError('redis is down')

    with CancelWatch(broken, poll_seconds=POLL):
        returned: int = spin(0.3)
    assert returned > 0


def test_nothing_goes_off_once_the_watch_is_over() -> None:
    with CancelWatch(Flag(), poll_seconds=POLL):
        pass
    # A late interrupt, and a stray signal, after the run: no RunCancelled.
    cancel_watch._main_thread_interrupter.interrupt()
    signal.pthread_kill(threading.main_thread().ident or 0, signal.SIGUSR2)
    spin(0.3)


def test_each_run_is_stopped_at_most_once_and_the_next_one_runs_normally() -> None:
    assert stopped_within(lambda: spin(LONG), Flag(after=0.2)) < PROMPT
    with CancelWatch(Flag(), poll_seconds=POLL):
        returned: int = spin(0.5)
    assert returned > 0
    assert stopped_within(lambda: spin(LONG), Flag(after=0.2)) < PROMPT


def _is_this_module(name: str) -> bool:
    return name == __name__


def _computes_here(seconds: float) -> None:
    spin(seconds)


def test_threads_still_running_the_runs_code_are_waited_for() -> None:
    # A thread the run's code started for itself, still computing after the
    # run's own thread was stopped (a parallel benchmark's GPU pool).
    leftover: threading.Thread = threading.Thread(target=_computes_here, args=(1.0,), name='gpu-pool')
    leftover.start()
    start: float = time.monotonic()
    cancel_watch.wait_for_threads_running(_is_this_module, poll_seconds=0.05)
    assert not leftover.is_alive()
    assert time.monotonic() - start >= 0.5


def test_a_thread_whose_join_was_interrupted_is_still_waited_for() -> None:
    # The engine's parallel benchmark joins its GPU pool thread; a cancel
    # interrupts that join, after which CPython 3.10 takes the thread for
    # stopped while it still runs, and join() returns at once.
    leftover: threading.Thread = threading.Thread(target=_computes_here, args=(3.0,), name='gpu-pool')
    leftover.start()
    assert stopped_within(leftover.join, Flag(after=0.3)) < PROMPT
    start: float = time.monotonic()
    cancel_watch.wait_for_threads_running(_is_this_module, poll_seconds=0.05)
    assert time.monotonic() - start >= 1.0
    assert threading.get_ident() != leftover.ident and leftover not in threading.enumerate()


def test_threads_that_dont_run_the_runs_code_or_are_daemons_are_not_waited_for() -> None:
    library_thread: threading.Thread = threading.Thread(target=time.sleep, args=(3.0,), name='library')
    daemon: threading.Thread = threading.Thread(target=_computes_here, args=(3.0,), name='daemon', daemon=True)
    library_thread.start()
    daemon.start()
    start: float = time.monotonic()
    cancel_watch.wait_for_threads_running(_is_this_module, poll_seconds=0.05)
    assert time.monotonic() - start < 0.5
    library_thread.join()
    daemon.join()
