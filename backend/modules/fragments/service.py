from sqlalchemy.orm import Session

from backend.modules.auth.models import User
from backend.modules.documents.service import DocumentService
from backend.modules.fragments.models import FragmentModelRecord
from backend.modules.fragments.schemas import FragmentToolRequest, SaveFragmentModelRequest
from backend.modules.tasks.schemas import TaskAccepted
from backend.modules.tasks.service import TaskService
from common.task_names import TaskName


class FragmentModelService(DocumentService[FragmentModelRecord, SaveFragmentModelRequest]):
    def __init__(self, db: Session) -> None:
        super().__init__(db, FragmentModelRecord, 'Model')

    def _apply(self, document: FragmentModelRecord, payload: SaveFragmentModelRequest) -> None:
        document.name = payload.name
        document.nodes = payload.nodes
        document.edges = payload.edges
        document.context = payload.context.model_dump()
        document.is_complete = payload.is_complete


class FragmentToolService:
    """Engine-side checks on a model spec (a raw FragmentModel), run by a worker."""

    def __init__(self, tasks: TaskService) -> None:
        self._tasks: TaskService = tasks

    def shape_trace(self, user: User, req: FragmentToolRequest) -> TaskAccepted:
        return self._dispatch(user, TaskName.SHAPE_TRACE_FRAGMENT, req)

    def validate(self, user: User, req: FragmentToolRequest) -> TaskAccepted:
        return self._dispatch(user, TaskName.VALIDATE_FRAGMENT, req)

    def build(self, user: User, req: FragmentToolRequest) -> TaskAccepted:
        return self._dispatch(user, TaskName.BUILD_FRAGMENT, req)

    def _dispatch(self, user: User, task_name: str, req: FragmentToolRequest) -> TaskAccepted:
        return self._tasks.dispatch(user, task_name, [req.yaml_config, req.context.model_dump()])
