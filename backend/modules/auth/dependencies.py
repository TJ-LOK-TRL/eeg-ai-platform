from typing import Annotated, Optional

from fastapi import Depends
from sqlalchemy.orm import Session
from starlette.requests import HTTPConnection

from backend.core.config import settings
from backend.core.dependencies import DbSession
from backend.core.errors import AuthenticationError
from backend.modules.auth.models import User
from backend.modules.auth.service import AuthService


def get_auth_service(db: DbSession) -> AuthService:
    return AuthService(db, settings)


def session_token(connection: HTTPConnection) -> Optional[str]:
    return connection.cookies.get(settings.session_cookie_name)


def user_for_connection(connection: HTTPConnection, db: Session) -> Optional[User]:
    """The signed-in user behind a request or WebSocket handshake, if any."""
    token: Optional[str] = session_token(connection)
    return AuthService(db, settings).resolve_session(token) if token else None


def get_current_user(connection: HTTPConnection, db: DbSession) -> User:
    user: Optional[User] = user_for_connection(connection, db)
    if user is None:
        raise AuthenticationError('Not signed in.')
    return user


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]
CurrentUser = Annotated[User, Depends(get_current_user)]
