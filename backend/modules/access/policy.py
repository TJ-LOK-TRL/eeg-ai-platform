from typing import Type

from sqlalchemy import ColumnElement

from backend.modules.access.ownership import OwnedMixin
from backend.modules.auth.models import User


class AccessPolicy:
    """
    The single place that decides which user-owned records a user may see
    and change. Repositories ask it for a query filter or a yes/no - nothing
    else in the backend compares owner ids.

    Today: private. A user sees and changes only their own records.

    Sharing later (public models, a team workspace, per-record grants) is a
    change to these methods plus whatever column/table backs it - e.g.
    `visible_clause` becoming `or_(owned, model.visibility == 'public')` -
    and no route or service has to change: they only ever ask "visible?" and
    "editable?", never "is it mine?".
    """

    def visible_clause(self, model: Type[OwnedMixin], user: User) -> ColumnElement[bool]:
        """SQL filter selecting the rows of `model` that `user` may see."""
        return model.owner_id == user.id

    def can_view(self, record: OwnedMixin, user: User) -> bool:
        return record.owner_id == user.id

    def can_edit(self, record: OwnedMixin, user: User) -> bool:
        return record.owner_id == user.id


access_policy: AccessPolicy = AccessPolicy()
