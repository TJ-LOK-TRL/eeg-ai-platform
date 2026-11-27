from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.core.errors import AuthenticationError, ConflictError, PermissionDeniedError
from backend.modules.auth.crypto import (
    burn_password_check,
    hash_password,
    hash_session_token,
    new_session_token,
    password_needs_rehash,
    verify_password,
)
from backend.modules.auth.models import User, UserSession
from backend.modules.auth.repository import SessionRepository, UserRepository

# One message for every login failure - never reveal whether it was the
# username or the password that was wrong.
_INVALID_CREDENTIALS: str = 'Invalid username or password.'


@dataclass(frozen=True)
class IssuedSession:
    # The raw token - goes into the cookie, never into the database.
    token: str
    expires_at: datetime


def normalize_username(username: str) -> str:
    return username.strip().lower()


class AuthService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self._db: Session = db
        self._settings: Settings = settings
        self._users: UserRepository = UserRepository(db)
        self._sessions: SessionRepository = SessionRepository(db)

    # ── accounts ──────────────────────────────────────────────────────────

    def register(self, username: str, password: str) -> User:
        """Self-service sign-up from the login page - only while enabled."""
        if not self._settings.allow_registration:
            raise PermissionDeniedError('Registration is disabled.')
        return self.create_user(username, password)

    def create_user(self, username: str, password: str) -> User:
        """Creates an account unconditionally (also used by the CLI)."""
        normalized: str = normalize_username(username)
        if self._users.get_by_username(normalized) is not None:
            raise ConflictError('That username is already taken.')
        user: User = self._users.add(User(username=normalized, password_hash=hash_password(password)))
        self._db.commit()
        return user

    def authenticate(self, username: str, password: str) -> User:
        user: Optional[User] = self._users.get_by_username(normalize_username(username))
        if user is None:
            burn_password_check(password)
            raise AuthenticationError(_INVALID_CREDENTIALS)
        if not verify_password(user.password_hash, password) or not user.is_active:
            raise AuthenticationError(_INVALID_CREDENTIALS)
        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
            self._db.commit()
        return user

    # ── sessions ──────────────────────────────────────────────────────────

    def open_session(self, user: User) -> IssuedSession:
        token: str = new_session_token()
        expires_at: datetime = datetime.now(timezone.utc) + timedelta(days=self._settings.session_ttl_days)
        self._sessions.add(UserSession(user_id=user.id, token_hash=hash_session_token(token), expires_at=expires_at))
        self._db.commit()
        return IssuedSession(token=token, expires_at=expires_at)

    def resolve_session(self, token: str) -> Optional[User]:
        """The user a session token belongs to, or None if it's unknown, expired or the account is disabled."""
        session: Optional[UserSession] = self._sessions.get_by_token_hash(hash_session_token(token))
        if session is None:
            return None
        if session.expires_at <= datetime.now(timezone.utc):
            self._sessions.delete(session)
            self._db.commit()
            return None
        if not session.user.is_active:
            return None
        return session.user

    def close_session(self, token: str) -> None:
        session: Optional[UserSession] = self._sessions.get_by_token_hash(hash_session_token(token))
        if session is not None:
            self._sessions.delete(session)
            self._db.commit()

    def purge_expired_sessions(self) -> int:
        removed: int = self._sessions.delete_expired(datetime.now(timezone.utc))
        self._db.commit()
        return removed
