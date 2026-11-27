from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

USERNAME_PATTERN: str = r'^[A-Za-z0-9_.-]+$'


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=USERNAME_PATTERN)
    password: str = Field(min_length=8, max_length=256)


class LoginRequest(BaseModel):
    # No format rules here - a login attempt shouldn't reveal them, it just fails.
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    created_at: datetime


class AuthOptions(BaseModel):
    allow_registration: bool
