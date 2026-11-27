from typing import List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel

from backend.modules.auth.dependencies import CurrentUser
from backend.modules.tasks.dependencies import TaskServiceDep
from backend.modules.tasks.schemas import TaskAccepted
from common.task_names import TaskName

# Per-dataset analyses, computed by a worker (the catalog itself is under
# /api/catalogs/datasets).
router: APIRouter = APIRouter(prefix='/api/datasets', tags=['datasets'])


class TopomapGridRequest(BaseModel):
    subjects: List[int]
    times: List[float]
    class_name: Optional[str] = None


@router.get('/{name}/analysis', response_model=TaskAccepted)
def get_dataset_analysis(
    name: str,
    user: CurrentUser,
    tasks: TaskServiceDep,
    subjects: Optional[List[int]] = Query(None),
    force_refresh: bool = False,
) -> TaskAccepted:
    return tasks.dispatch(user, TaskName.DATASET_ANALYSIS, [name, subjects, force_refresh])


@router.post('/{name}/topomap-grid', response_model=TaskAccepted)
def get_dataset_topomap_grid(name: str, req: TopomapGridRequest, user: CurrentUser, tasks: TaskServiceDep) -> TaskAccepted:
    return tasks.dispatch(user, TaskName.DATASET_TOPOMAP_GRID, [name, req.subjects, req.times, req.class_name])
