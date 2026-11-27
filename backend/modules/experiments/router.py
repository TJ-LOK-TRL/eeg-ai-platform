from typing import Annotated, List

from fastapi import APIRouter, Depends

from backend.core.dependencies import DbSession
from backend.modules.auth.dependencies import CurrentUser
from backend.modules.experiments.models import ExperimentRecord
from backend.modules.experiments.schemas import ExperimentDetail, ExperimentSummary, SaveExperimentRequest
from backend.modules.experiments.service import ExperimentService

# Saved experiments only - running one is a Run (see modules/runs).
router: APIRouter = APIRouter(prefix='/api/experiments', tags=['experiments'])


def _experiments(db: DbSession) -> ExperimentService:
    return ExperimentService(db)


Experiments = Annotated[ExperimentService, Depends(_experiments)]


@router.get('', response_model=List[ExperimentSummary])
def list_experiments(user: CurrentUser, experiments: Experiments) -> List[ExperimentRecord]:
    return experiments.list(user)


@router.get('/{experiment_id}', response_model=ExperimentDetail)
def get_experiment(experiment_id: int, user: CurrentUser, experiments: Experiments) -> ExperimentRecord:
    return experiments.get(user, experiment_id)


@router.post('', response_model=ExperimentSummary, status_code=201)
def create_experiment(req: SaveExperimentRequest, user: CurrentUser, experiments: Experiments) -> ExperimentRecord:
    return experiments.create(user, req)


@router.put('/{experiment_id}', response_model=ExperimentSummary)
def update_experiment(experiment_id: int, req: SaveExperimentRequest, user: CurrentUser, experiments: Experiments) -> ExperimentRecord:
    return experiments.update(user, experiment_id, req)


@router.delete('/{experiment_id}', status_code=204)
def delete_experiment(experiment_id: int, user: CurrentUser, experiments: Experiments) -> None:
    experiments.delete(user, experiment_id)
