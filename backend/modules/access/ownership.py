from typing import Optional

from sqlalchemy import ForeignKey, Integer
from sqlalchemy.orm import Mapped, mapped_column


class OwnedMixin:
    """
    Marks a record as belonging to a user. It only *stores* the owner - who
    may see or change the record is decided by access/policy.py alone.

    Nullable only for rows that predate accounts; they're visible to nobody
    until assigned with `python -m backend.cli claim-unowned`. Everything
    created through the API always gets an owner. Deleting a user deletes
    what they own.
    """

    owner_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey('users.id', ondelete='CASCADE'), nullable=True, index=True,
    )
