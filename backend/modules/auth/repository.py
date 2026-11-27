from datetime import datetime
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.modules.auth.models import User, UserSession


class UserRepository:
    def __init__(self, db: Session) -> None:
        self._db: Session = db

    def get(self, user_id: int) -> Optional[User]:
        return self._db.get(User, user_id)

    def get_by_username(self, username: str) -> Optional[User]:
        return self._db.scalars(select(User).where(User.username == username)).one_or_none()

    def add(self, user: User) -> User:
        self._db.add(user)
        self._db.flush()
        return user


class SessionRepository:
    def __init__(self, db: Session) -> None:
        self._db: Session = db

    def get_by_token_hash(self, token_hash: str) -> Optional[UserSession]:
        return self._db.scalars(select(UserSession).where(UserSession.token_hash == token_hash)).one_or_none()

    def add(self, session: UserSession) -> UserSession:
        self._db.add(session)
        self._db.flush()
        return session

    def delete(self, session: UserSession) -> None:
        self._db.delete(session)

    def delete_expired(self, now: datetime) -> int:
        result = self._db.execute(delete(UserSession).where(UserSession.expires_at <= now))
        return int(result.rowcount or 0)
