from typing import Annotated, List

from fastapi import APIRouter, Depends

from backend.core.dependencies import DbSession
from backend.modules.auth.dependencies import CurrentUser
from backend.modules.preprocessing.models import PreprocessingPipelineRecord
from backend.modules.preprocessing.schemas import PipelineDetail, PipelineSummary, SavePipelineRequest
from backend.modules.preprocessing.service import PipelineService

router: APIRouter = APIRouter(prefix='/api/preprocessing/pipelines', tags=['preprocessing'])


def _pipelines(db: DbSession) -> PipelineService:
    return PipelineService(db)


Pipelines = Annotated[PipelineService, Depends(_pipelines)]


@router.get('', response_model=List[PipelineSummary])
def list_pipelines(user: CurrentUser, pipelines: Pipelines) -> List[PreprocessingPipelineRecord]:
    return pipelines.list(user)


@router.get('/{pipeline_id}', response_model=PipelineDetail)
def get_pipeline(pipeline_id: int, user: CurrentUser, pipelines: Pipelines) -> PreprocessingPipelineRecord:
    return pipelines.get(user, pipeline_id)


@router.post('', response_model=PipelineSummary, status_code=201)
def create_pipeline(req: SavePipelineRequest, user: CurrentUser, pipelines: Pipelines) -> PreprocessingPipelineRecord:
    return pipelines.create(user, req)


@router.put('/{pipeline_id}', response_model=PipelineSummary)
def update_pipeline(pipeline_id: int, req: SavePipelineRequest, user: CurrentUser, pipelines: Pipelines) -> PreprocessingPipelineRecord:
    return pipelines.update(user, pipeline_id, req)


@router.delete('/{pipeline_id}', status_code=204)
def delete_pipeline(pipeline_id: int, user: CurrentUser, pipelines: Pipelines) -> None:
    pipelines.delete(user, pipeline_id)
