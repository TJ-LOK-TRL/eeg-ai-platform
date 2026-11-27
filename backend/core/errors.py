from typing import Any, Dict, List, Type

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

# Domain errors: what services raise when a request can't be honoured. They
# carry no HTTP knowledge - services stay usable from the CLI and background
# jobs - and are translated to HTTP responses in exactly one place, below.


class DomainError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message: str = message

    def payload(self) -> Dict[str, Any]:
        """The response body. Subclasses with more to say than a message extend it."""
        return {'detail': self.message}


class NotFoundError(DomainError):
    """The resource doesn't exist - or exists but isn't visible to the caller."""


class PermissionDeniedError(DomainError):
    """Visible to the caller, but the action isn't allowed."""


class ConflictError(DomainError):
    """The action clashes with the resource's current state."""


class AuthenticationError(DomainError):
    """No valid session, or bad credentials."""


class InvalidConfigError(DomainError):
    """A run configuration the engine rejects. Carries every problem found."""

    def __init__(self, message: str, issues: List[Dict[str, Any]]) -> None:
        super().__init__(message)
        self.issues: List[Dict[str, Any]] = issues

    def payload(self) -> Dict[str, Any]:
        return {**super().payload(), 'issues': self.issues}


class ServiceUnavailableError(DomainError):
    """A worker needed to answer the request did not, in time or at all."""


_STATUS_BY_ERROR: Dict[Type[DomainError], int] = {
    NotFoundError: 404,
    PermissionDeniedError: 403,
    ConflictError: 409,
    AuthenticationError: 401,
    InvalidConfigError: 422,
    ServiceUnavailableError: 503,
}


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DomainError)
    async def handle_domain_error(_request: Request, exc: DomainError) -> JSONResponse:
        status_code: int = next((code for error_type, code in _STATUS_BY_ERROR.items() if isinstance(exc, error_type)), 400)
        return JSONResponse(exc.payload(), status_code=status_code)
