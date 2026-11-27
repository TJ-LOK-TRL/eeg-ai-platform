from __future__ import annotations

import gc
from typing import Any, Dict, Optional

import redis
from celery import Task, states
from celery.exceptions import Ignore
from celery.signals import task_failure, task_postrun, task_prerun, task_success

from common.run_cancel import cancel_requested, is_cancelled
from common.run_events import Heartbeat, RunEvent, RunEventType, publish_run_event
from common.task_names import TRACKED_RUN_TASKS
from workers.shared.cancel_watch import CancelWatch, RunCancelled, wait_for_threads_running
from workers.shared.config import settings

# Reports the lifecycle of every tracked run task (see TRACKED_RUN_TASKS) to
# the backend through Celery's own signals, so the tasks themselves stay pure
# "run the engine" code with no bookkeeping. Imported by workers/celery_app.py
# (via `include`), which is what connects these handlers in every worker
# process.

# The engine, as the workers import it: what a run computes.
ENGINE_PACKAGE: str = 'src'


def _is_engine_module(name: str) -> bool:
    return name == ENGINE_PACKAGE or name.startswith(f'{ENGINE_PACKAGE}.')


class RunTask(Task):
    """
    Base class for tracked run tasks: the task runs inside a CancelWatch on
    its run's cancel flag (common/run_cancel.py), so a cancelled run - still
    queued or already running - stops where it is (see cancel_watch.py). It
    then ends as ignored: no result is kept, and _on_postrun below reports it
    as cancelled.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        client: redis.Redis = redis.Redis.from_url(settings.celery_broker_url)
        task_id: str = self.request.id
        try:
            with CancelWatch(lambda: cancel_requested(client, task_id)):
                return super().__call__(*args, **kwargs)
        except RunCancelled:
            pass
        finally:
            client.close()
        # What the engine runs in threads of its own isn't stopped with the
        # task's thread; the next run must not compute beside it.
        wait_for_threads_running(_is_engine_module)
        # Raised here, not inside the except block, so the stopped run's
        # frames - and the data and GPU memory they hold - aren't kept alive
        # as Ignore's context; collected now, before the next run starts,
        # rather than whenever the garbage collector next gets to them.
        gc.collect()
        raise Ignore()


# task_id -> its running Heartbeat. Per process: under --pool=solo there is
# one task at a time, under prefork each child keeps its own.
_heartbeats: Dict[str, Heartbeat] = {}


def _is_tracked(task: Optional[Task]) -> bool:
    return task is not None and task.name in TRACKED_RUN_TASKS


def _publish(event_type: RunEventType, task: Task, task_id: str, payload: Optional[Dict[str, Any]] = None) -> None:
    publish_run_event(
        settings.celery_broker_url,
        RunEvent(type=event_type, task_id=task_id, task_name=task.name, payload=payload or {}),
    )


@task_prerun.connect
def _on_prerun(task_id: str, task: Task, **_: Any) -> None:
    if not _is_tracked(task) or is_cancelled(settings.celery_broker_url, task_id):
        return
    heartbeat: Heartbeat = Heartbeat(settings.celery_broker_url, task_id)
    heartbeat.start()
    _heartbeats[task_id] = heartbeat
    _publish('started', task, task_id)


@task_success.connect
def _on_success(sender: Task, result: Any, **_: Any) -> None:
    if not _is_tracked(sender):
        return
    _publish('succeeded', sender, sender.request.id, result if isinstance(result, dict) else {'result': result})


@task_failure.connect
def _on_failure(sender: Task, task_id: str, exception: BaseException, **_: Any) -> None:
    if not _is_tracked(sender):
        return
    message: str = str(exception) or type(exception).__name__
    _publish('failed', sender, task_id, {'error': message})


@task_postrun.connect
def _on_postrun(task_id: str, task: Task, state: Optional[str] = None, **_: Any) -> None:
    # Ignored is how RunTask ends a cancelled run, and only that.
    if _is_tracked(task) and state == states.IGNORED:
        _publish('cancelled', task, task_id)
    heartbeat: Optional[Heartbeat] = _heartbeats.pop(task_id, None)
    if heartbeat is not None:
        heartbeat.stop()
