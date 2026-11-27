from __future__ import annotations

import ctypes
import logging
import signal
import sys
import threading
import time
from abc import ABC, abstractmethod
from types import FrameType, TracebackType
from typing import Any, Callable, Dict, List, Optional, Type, TypeAlias, Union

# How a worker stops a run it is computing once the run is cancelled - the
# one place that decides it, for every kind of run (see RunTask in
# run_lifecycle.py, which wraps every tracked run in a CancelWatch).
#
# The run is stopped inside the worker process, in the thread computing it:
# that thread gets a RunCancelled exception wherever it is, which unwinds the
# engine's call stack like Ctrl+C would. Nothing else about the computation
# changes - it runs in the same process and thread as ever, and a run that
# isn't cancelled is never touched. The alternatives don't fit a worker that
# runs one run at a time in its only process (--pool=solo, because CUDA does
# not survive fork()): Celery's revoke(terminate=True) kills that process,
# taking the worker down with it; and the engine's own hooks (a training
# callback's per-epoch stop, a hook between subjects) only come by between
# epochs or subjects, which for a classical model - one grid search per fold,
# features computed in joblib pools - can be hours apart.
#
# What the interrupt doesn't reach: a single long call into compiled code (it
# is raised once that call returns), and a thread the engine started for
# itself that doesn't stop when its caller is interrupted (a parallel
# benchmark's GPU pool) - wait_for_threads_running keeps the next run from
# starting beside such a thread until it ends.

logger: logging.Logger = logging.getLogger(__name__)

# How often a running run's cancel flag is read: about the longest a cancel
# waits before the run is interrupted.
POLL_SECONDS: float = 1.0

# The signal that interrupts the main thread. Celery uses SIGUSR1 (dump
# tracebacks); SIGUSR2 only for its remote debugger when CELERY_RDBSIG is set,
# and that handler is still called for every SIGUSR2 that isn't a cancel.
_SIGNAL: signal.Signals = signal.SIGUSR2

# What signal.signal() returns: the handler it replaced.
SignalHandler: TypeAlias = Union[Callable[[int, Optional[FrameType]], Any], int, signal.Handlers, None]


class RunCancelled(BaseException):
    """
    Raised inside a run's computation when the run is cancelled. A
    BaseException, like KeyboardInterrupt, so that code handling failures
    (`except Exception`) lets it through instead of carrying on - a benchmark
    recording a failed combination and moving to the next, a grid search
    scoring a failed candidate. joblib, on its way out, terminates the worker
    processes of the pool it was waiting on, as it does for Ctrl+C.
    """


class _Interrupter(ABC):
    """Raises RunCancelled in one thread, the armed one, from another."""

    @abstractmethod
    def arm(self) -> None:
        """From the thread to interrupt, before the code that may be interrupted."""

    @abstractmethod
    def interrupt(self) -> None:
        """From any other thread: RunCancelled in the armed thread, unless it was disarmed since."""

    @abstractmethod
    def disarm(self) -> None:
        """From the armed thread, once the code that may be interrupted is done."""


class _MainThreadInterrupter(_Interrupter):
    """
    The main thread - where a --pool=solo worker runs its task - is
    interrupted with a signal sent to it, whose handler raises RunCancelled. A
    signal also wakes the thread from whatever it is blocked on (a lock, a
    sleep, a socket, a joblib pool's results), so it is interrupted at once
    rather than when that returns. One per process, as signal handlers are.
    """

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._installed: bool = False
        self._previous: SignalHandler = None
        self._armed: bool = False
        # An interrupt sent and not yet raised.
        self._pending: bool = False

    def arm(self) -> None:
        if not self._installed:
            # signal.signal() only works from the main thread - this one.
            self._previous = signal.signal(_SIGNAL, self._on_signal)
            self._installed = True
        with self._lock:
            self._armed = True
            self._pending = False

    def interrupt(self) -> None:
        main_thread_id: Optional[int] = threading.main_thread().ident
        with self._lock:
            if not self._armed or self._pending or main_thread_id is None:
                return
            self._pending = True
            signal.pthread_kill(main_thread_id, _SIGNAL)

    def disarm(self) -> None:
        with self._lock:
            self._armed = False
            # A signal already on its way is then passed on (see _on_signal).
            self._pending = False

    def _on_signal(self, signum: int, frame: Optional[FrameType]) -> None:
        # Runs in the main thread between two of its bytecodes, possibly while
        # it holds self._lock (in arm/disarm) - so it must not take it. The
        # interrupt is consumed here, so it is raised at most once.
        if self._pending:
            self._pending = False
            raise RunCancelled()
        if callable(self._previous):
            self._previous(signum, frame)


class _ThreadInterrupter(_Interrupter):
    """
    Any other thread (a worker run with --pool=threads) is interrupted with
    CPython's PyThreadState_SetAsyncExc, which raises RunCancelled at that
    thread's next bytecode - so a thread blocked in a wait sees it only once
    the wait returns.
    """

    def __init__(self, thread_id: int) -> None:
        self._thread_id: int = thread_id
        self._lock: threading.Lock = threading.Lock()
        self._armed: bool = False

    def arm(self) -> None:
        with self._lock:
            self._armed = True

    def interrupt(self) -> None:
        with self._lock:
            if self._armed:
                self._armed = False
                _set_async_exception(self._thread_id, RunCancelled)

    def disarm(self) -> None:
        with self._lock:
            self._armed = False
            # One not raised yet must not go off after the watch is over.
            _set_async_exception(self._thread_id, None)


def _set_async_exception(thread_id: int, exception: Optional[Type[BaseException]]) -> None:
    """Sets (or with None, clears) the exception a thread raises at its next bytecode."""
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id), ctypes.py_object(exception) if exception is not None else None,
    )


_main_thread_interrupter: _MainThreadInterrupter = _MainThreadInterrupter()


def _interrupter_for_current_thread() -> _Interrupter:
    if threading.current_thread() is threading.main_thread():
        return _main_thread_interrupter
    return _ThreadInterrupter(threading.get_ident())


class CancelWatch:
    """
    Stops the code it wraps when its run is cancelled, wherever that code is,
    by raising RunCancelled out of the `with`:

    - on entry, if the run was cancelled while still queued (it never starts);
    - while it runs: a watcher thread reads the cancel flag every
      `poll_seconds` and interrupts the thread that entered the watch;
    - on exit, if the cancel came just as it finished, or the interrupt
      surfaced as another exception - a cancelled run never reports a result.

    A watch is for one run: enter it once, from the thread that computes.
    """

    def __init__(self, cancelled: Callable[[], bool], poll_seconds: float = POLL_SECONDS) -> None:
        self._cancelled: Callable[[], bool] = cancelled
        self._poll_seconds: float = poll_seconds
        self._done: threading.Event = threading.Event()
        self._interrupter: Optional[_Interrupter] = None
        self._watcher: threading.Thread = threading.Thread(target=self._watch, name='cancel-watch', daemon=True)

    def __enter__(self) -> CancelWatch:
        if self._is_cancelled():
            raise RunCancelled()
        self._interrupter = _interrupter_for_current_thread()
        self._interrupter.arm()
        self._watcher.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self._done.set()
        if self._interrupter is not None:
            self._interrupter.disarm()
        self._watcher.join(timeout=self._poll_seconds)
        # A worker shutting down (SystemExit, KeyboardInterrupt) and a
        # RunCancelled already on its way are left as they are.
        if (exc_type is None or issubclass(exc_type, Exception)) and self._is_cancelled():
            raise RunCancelled()

    def _watch(self) -> None:
        while not self._done.wait(self._poll_seconds):
            if self._is_cancelled():
                if self._interrupter is not None:
                    self._interrupter.interrupt()
                return

    def _is_cancelled(self) -> bool:
        try:
            return self._cancelled()
        except Exception:
            # A flag that can't be read (a Redis hiccup) is not a cancel: the
            # run goes on, and the watcher reads it again next time.
            logger.warning('Could not read whether the run was cancelled', exc_info=True)
            return False


def wait_for_threads_running(
    is_run_module: Callable[[str], bool],
    poll_seconds: float = 0.5,
    report_every_seconds: float = 30.0,
) -> None:
    """
    For after a cancelled run has unwound in its own thread: waits until no
    other thread is still running the run's code - a non-daemon thread with a
    frame from a module `is_run_module` accepts - so the next run never
    computes beside what is left of this one (sharing the GPU and the global
    random state, which would change its results).

    Such a thread is one the run's code started for itself and doesn't stop
    when its caller is interrupted - a parallel benchmark's GPU pool - so it
    is waited for, not interrupted: it ends when its current piece of work
    does. Daemon threads are left, as the interpreter leaves them at exit,
    and so are threads that only serve libraries (joblib's executor manager,
    which outlives every run).

    Polled, not joined: when the interrupt lands in the run's own join() of
    such a thread, CPython 3.10's join() handles the exception by marking the
    still-running thread as stopped, and every later join() of it returns at
    once - so whether it still runs is read from its stack instead.
    """
    reported_at: Optional[float] = None
    while True:
        threads: List[threading.Thread] = _threads_running(is_run_module)
        if not threads:
            return
        if reported_at is None or time.monotonic() - reported_at >= report_every_seconds:
            logger.warning('The cancelled run is still computing in %s; the next run waits for it to end',
                           ', '.join(thread.name for thread in threads))
            reported_at = time.monotonic()
        time.sleep(poll_seconds)


def _threads_running(is_run_module: Callable[[str], bool]) -> List[threading.Thread]:
    frames: Dict[int, FrameType] = sys._current_frames()
    found: List[threading.Thread] = []
    for thread in threading.enumerate():
        if thread.daemon or thread is threading.current_thread() or thread.ident not in frames:
            continue
        frame: Optional[FrameType] = frames[thread.ident]
        while frame is not None:
            if is_run_module(str(frame.f_globals.get('__name__', ''))):
                found.append(thread)
                break
            frame = frame.f_back
    return found
