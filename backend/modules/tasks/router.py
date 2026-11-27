from fastapi import APIRouter

from backend.modules.auth.dependencies import CurrentUser
from backend.modules.tasks.dependencies import TaskServiceDep
from backend.modules.tasks.schemas import TaskStatus

# One status endpoint for every task the API starts (catalogs, shape traces,
# dataset analyses, ...) - each feature only has to start its task.
router: APIRouter = APIRouter(prefix='/api/tasks', tags=['tasks'])


@router.get('/{task_id}', response_model=TaskStatus)
def get_task_status(task_id: str, user: CurrentUser, tasks: TaskServiceDep) -> TaskStatus:
    return tasks.status(user, task_id)
