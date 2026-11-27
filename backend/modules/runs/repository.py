from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.modules.documents.repository import OwnedRepository
from backend.modules.runs.models import Run, RunStatus


class RunRepository(OwnedRepository[Run]):
    def __init__(self, db: Session) -> None:
        super().__init__(db, Run, 'Run')

    # System-side lookups (worker events, the monitor) - not on behalf of a
    # user, so deliberately not filtered by the access policy.

    def get_by_task_id(self, task_id: str) -> Optional[Run]:
        return self._db.scalars(select(Run).where(Run.task_id == task_id)).one_or_none()

    def list_with_status(self, status: RunStatus) -> List[Run]:
        return list(self._db.scalars(select(Run).where(Run.status == status.value)).all())
