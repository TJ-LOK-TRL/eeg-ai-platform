from typing import Optional

from fastapi import APIRouter, Request, Response

from backend.core.config import settings
from backend.modules.auth.dependencies import AuthServiceDep, CurrentUser, session_token
from backend.modules.auth.models import User
from backend.modules.auth.schemas import AuthOptions, LoginRequest, RegisterRequest, UserOut
from backend.modules.auth.service import IssuedSession

# The only router mounted without the app-wide sign-in requirement (see
# main.py) - signing in can't require being signed in. /me is the one
# endpoint here that does, via its own CurrentUser parameter.
router: APIRouter = APIRouter(prefix='/api/auth', tags=['auth'])


def _set_session_cookie(response: Response, issued: IssuedSession) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=issued.token,
        max_age=settings.session_ttl_days * 24 * 3600,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite='lax',
        path='/',
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.session_cookie_name,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite='lax',
        path='/',
    )


@router.get('/options', response_model=AuthOptions)
def get_options() -> AuthOptions:
    return AuthOptions(allow_registration=settings.allow_registration)


@router.post('/register', response_model=UserOut, status_code=201)
def register(req: RegisterRequest, response: Response, auth: AuthServiceDep) -> User:
    user: User = auth.register(req.username, req.password)
    _set_session_cookie(response, auth.open_session(user))
    return user


@router.post('/login', response_model=UserOut)
def login(req: LoginRequest, response: Response, auth: AuthServiceDep) -> User:
    user: User = auth.authenticate(req.username, req.password)
    _set_session_cookie(response, auth.open_session(user))
    return user


@router.post('/logout', status_code=204)
def logout(request: Request, response: Response, auth: AuthServiceDep) -> None:
    token: Optional[str] = session_token(request)
    if token:
        auth.close_session(token)
    _clear_session_cookie(response)


@router.get('/me', response_model=UserOut)
def me(user: CurrentUser) -> User:
    return user
