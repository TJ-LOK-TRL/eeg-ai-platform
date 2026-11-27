import asyncio
from typing import Annotated, Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, WebSocket

from backend.core.config import settings
from backend.core.db import session_scope
from backend.core.dependencies import DbSession
from backend.core.errors import NotFoundError
from backend.modules.auth.dependencies import CurrentUser, user_for_connection
from backend.modules.auth.models import User
from backend.modules.runs.models import Run, RunKind
from backend.modules.runs.progress import progress_history, relay_progress
from backend.modules.runs.repository import RunRepository
from backend.modules.runs.schemas import RunConfig, RunDetail, RunStarted, RunSummary, StartRunRequest, ValidateRunConfig, ValidationReport
from backend.modules.runs.service import RunService
from backend.modules.runs.validation import RunConfigValidator
from backend.modules.tasks.dependencies import TaskServiceDep

router: APIRouter = APIRouter(prefix='/api/runs', tags=['runs'])

# WebSocket routes authenticate themselves (a handshake can't go through the
# HTTP sign-in dependency the app mounts on `router`), see run_progress_ws.
ws_router: APIRouter = APIRouter(prefix='/api/runs', tags=['runs'])


def _validator(tasks: TaskServiceDep) -> RunConfigValidator:
    return RunConfigValidator(tasks, settings.validation_timeout_seconds)


Validator = Annotated[RunConfigValidator, Depends(_validator)]


def _runs(db: DbSession, tasks: TaskServiceDep, validator: Validator) -> RunService:
    return RunService(db, tasks, validator, settings.celery_broker_url)


Runs = Annotated[RunService, Depends(_runs)]


@router.get('', response_model=List[RunSummary])
def list_runs(user: CurrentUser, runs: Runs, kind: Optional[RunKind] = None) -> List[RunSummary]:
    return [RunService.to_summary(run) for run in runs.list(user, kind)]


@router.post('', response_model=RunStarted, status_code=202)
def start_run(req: Annotated[StartRunRequest, Body(discriminator='kind')], user: CurrentUser, runs: Runs) -> RunStarted:
    return runs.start(user, req)


# Signed in like every route here, though nothing is read or written: the
# check costs a worker round trip, which only users may spend.
@router.post('/validate', response_model=ValidationReport)
def validate_run_config(req: ValidateRunConfig, validator: Validator) -> ValidationReport:
    return validator.validate(req.kind, req.yaml_config)


@router.get('/{run_id}', response_model=RunDetail)
def get_run(run_id: int, user: CurrentUser, runs: Runs) -> RunDetail:
    return RunService.to_detail(runs.get(user, run_id))


@router.get('/{run_id}/config', response_model=RunConfig)
def get_run_config(run_id: int, user: CurrentUser, runs: Runs) -> RunConfig:
    return runs.config(user, run_id)


@router.delete('/{run_id}', status_code=204)
def delete_run(run_id: int, user: CurrentUser, runs: Runs) -> None:
    runs.delete(user, run_id)


@router.post('/{run_id}/cancel', response_model=RunSummary)
def cancel_run(run_id: int, user: CurrentUser, runs: Runs) -> RunSummary:
    return RunService.to_summary(runs.cancel(user, run_id))


@router.get('/{run_id}/progress', response_model=List[Dict[str, Any]])
def get_run_progress(run_id: int, user: CurrentUser, runs: Runs) -> List[Dict[str, Any]]:
    return progress_history(runs.get(user, run_id).task_id)


def _task_id_for(websocket: WebSocket, run_id: int) -> Optional[str]:
    # A short-lived session just for the check - a request-scoped one would
    # hold a DB connection for as long as the socket stays open.
    with session_scope() as db:
        user: Optional[User] = user_for_connection(websocket, db)
        if user is None:
            return None
        try:
            run: Run = RunRepository(db).get_visible(user, run_id)
        except NotFoundError:
            return None
        return run.task_id


@ws_router.websocket('/{run_id}/progress/ws')
async def run_progress_ws(websocket: WebSocket, run_id: int) -> None:
    task_id: Optional[str] = await asyncio.to_thread(_task_id_for, websocket, run_id)
    if task_id is None:
        # Closing before accept() rejects the handshake.
        await websocket.close(code=1008)
        return
    await websocket.accept()
    await relay_progress(websocket, task_id)
