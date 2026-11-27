from typing import Any, Generic, List, Optional, Type, TypeVar

from sqlalchemy import ColumnElement, select
from sqlalchemy.orm import Session

from backend.core.errors import NotFoundError, PermissionDeniedError
from backend.modules.access.ownership import OwnedMixin
from backend.modules.access.policy import AccessPolicy, access_policy
from backend.modules.auth.models import User

TOwned = TypeVar('TOwned', bound=OwnedMixin)


class OwnedRepository(Generic[TOwned]):
    """
    Data access for any user-owned model, always filtered through the
    AccessPolicy - so no query in a service can forget to scope by user.

    A record the user can't see is reported as not found (never as
    forbidden), so ids of other users' records leak nothing.
    """

    def __init__(self, db: Session, model: Type[TOwned], label: str, policy: AccessPolicy = access_policy) -> None:
        self._db: Session = db
        self._model: Type[TOwned] = model
        self._label: str = label
        self._policy: AccessPolicy = policy

    def list_visible(self, user: User, *order_by: Any, where: Optional[ColumnElement[bool]] = None) -> List[TOwned]:
        query = select(self._model).where(self._policy.visible_clause(self._model, user))
        if where is not None:
            query = query.where(where)
        return list(self._db.scalars(query.order_by(*order_by)).all())

    def get_visible(self, user: User, record_id: int) -> TOwned:
        record: Optional[TOwned] = self._db.get(self._model, record_id)
        if record is None or not self._policy.can_view(record, user):
            raise NotFoundError(f'{self._label} {record_id} not found.')
        return record

    def get_editable(self, user: User, record_id: int) -> TOwned:
        record: TOwned = self.get_visible(user, record_id)
        if not self._policy.can_edit(record, user):
            raise PermissionDeniedError(f'You can\'t change {self._label.lower()} {record_id}.')
        return record

    def add(self, record: TOwned) -> TOwned:
        self._db.add(record)
        self._db.flush()
        return record

    def delete(self, record: TOwned) -> None:
        self._db.delete(record)
