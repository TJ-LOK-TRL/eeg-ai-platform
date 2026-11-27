from enum import Enum
from typing import Dict

from fastapi import APIRouter

from backend.modules.auth.dependencies import CurrentUser
from backend.modules.tasks.dependencies import TaskServiceDep
from backend.modules.tasks.schemas import TaskAccepted
from common.task_names import TaskName

router: APIRouter = APIRouter(prefix='/api/catalogs', tags=['catalogs'])


class Catalog(str, Enum):
    """What the engine offers, introspected by a worker - the same for every user."""

    BLOCKS = 'blocks'
    PREPROCESSING = 'preprocessing'
    EVALUATION = 'evaluation'
    TRAINER = 'trainer'
    DATASETS = 'datasets'
    CLASSICAL = 'classical'


_CATALOG_TASKS: Dict[Catalog, str] = {
    Catalog.BLOCKS: TaskName.BLOCK_CATALOG,
    Catalog.PREPROCESSING: TaskName.PREPROCESSING_CATALOG,
    Catalog.EVALUATION: TaskName.EVALUATION_CATALOG,
    Catalog.TRAINER: TaskName.TRAINER_CATALOG,
    Catalog.DATASETS: TaskName.DATASET_CATALOG,
    Catalog.CLASSICAL: TaskName.CLASSICAL_CATALOG,
}


@router.get('/{catalog}', response_model=TaskAccepted)
def get_catalog(catalog: Catalog, user: CurrentUser, tasks: TaskServiceDep) -> TaskAccepted:
    return tasks.dispatch(user, _CATALOG_TASKS[catalog])
