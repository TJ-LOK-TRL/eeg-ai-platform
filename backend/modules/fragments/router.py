from typing import Annotated, List

from fastapi import APIRouter, Depends

from backend.core.dependencies import DbSession
from backend.modules.auth.dependencies import CurrentUser
from backend.modules.fragments.models import FragmentModelRecord
from backend.modules.fragments.schemas import (
    FragmentModelDetail,
    FragmentModelSummary,
    FragmentToolRequest,
    SaveFragmentModelRequest,
)
from backend.modules.fragments.service import FragmentModelService, FragmentToolService
from backend.modules.tasks.dependencies import TaskServiceDep
from backend.modules.tasks.schemas import TaskAccepted

router: APIRouter = APIRouter(prefix='/api/fragments', tags=['fragments'])


def _models(db: DbSession) -> FragmentModelService:
    return FragmentModelService(db)


def _tools(tasks: TaskServiceDep) -> FragmentToolService:
    return FragmentToolService(tasks)


Models = Annotated[FragmentModelService, Depends(_models)]
Tools = Annotated[FragmentToolService, Depends(_tools)]


# ── engine tools ──────────────────────────────────────────────────────────

@router.post('/shape-trace', response_model=TaskAccepted)
def shape_trace(req: FragmentToolRequest, user: CurrentUser, tools: Tools) -> TaskAccepted:
    return tools.shape_trace(user, req)


@router.post('/validate', response_model=TaskAccepted)
def validate(req: FragmentToolRequest, user: CurrentUser, tools: Tools) -> TaskAccepted:
    return tools.validate(user, req)


@router.post('/build', response_model=TaskAccepted)
def build(req: FragmentToolRequest, user: CurrentUser, tools: Tools) -> TaskAccepted:
    return tools.build(user, req)


# ── saved models ──────────────────────────────────────────────────────────

@router.get('/models', response_model=List[FragmentModelSummary])
def list_models(user: CurrentUser, models: Models) -> List[FragmentModelRecord]:
    return models.list(user)


@router.get('/models/{model_id}', response_model=FragmentModelDetail)
def get_model(model_id: int, user: CurrentUser, models: Models) -> FragmentModelRecord:
    return models.get(user, model_id)


@router.post('/models', response_model=FragmentModelSummary, status_code=201)
def create_model(req: SaveFragmentModelRequest, user: CurrentUser, models: Models) -> FragmentModelRecord:
    return models.create(user, req)


@router.put('/models/{model_id}', response_model=FragmentModelSummary)
def update_model(model_id: int, req: SaveFragmentModelRequest, user: CurrentUser, models: Models) -> FragmentModelRecord:
    return models.update(user, model_id, req)


@router.delete('/models/{model_id}', status_code=204)
def delete_model(model_id: int, user: CurrentUser, models: Models) -> None:
    models.delete(user, model_id)
