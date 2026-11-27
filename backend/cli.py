"""
Server-side account administration.

    python -m backend.cli create-user <username> [--claim-unowned]
    python -m backend.cli claim-unowned <username>

Passwords are always prompted for (never taken as an argument, so they don't
end up in shell history or `ps`).
"""

from __future__ import annotations

import argparse
import getpass
import sys
from typing import List, Optional, Sequence, Type

from pydantic import ValidationError
from sqlalchemy import update
from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.core.db import session_scope
from backend.core.errors import DomainError
from backend.models import Base
from backend.modules.access.ownership import OwnedMixin
from backend.modules.auth.models import User
from backend.modules.auth.repository import UserRepository
from backend.modules.auth.schemas import RegisterRequest
from backend.modules.auth.service import AuthService, normalize_username


def _owned_models() -> List[Type[OwnedMixin]]:
    return [mapper.class_ for mapper in Base.registry.mappers if issubclass(mapper.class_, OwnedMixin)]


def _prompt_password() -> str:
    password: str = getpass.getpass('Password: ')
    if password != getpass.getpass('Repeat password: '):
        raise SystemExit('Passwords do not match.')
    return password


def _claim_unowned(db: Session, user: User) -> None:
    """Gives every record that predates accounts (owner_id IS NULL) to `user`."""
    for model in _owned_models():
        result = db.execute(update(model).where(model.owner_id.is_(None)).values(owner_id=user.id))
        table_name: str = getattr(model, '__tablename__')
        print(f'  {table_name}: {result.rowcount} record(s) assigned to {user.username}')
    db.commit()


def create_user(username: str, claim_unowned: bool) -> None:
    password: str = _prompt_password()
    # Same rules as the sign-up form.
    RegisterRequest(username=username, password=password)
    with session_scope() as db:
        user: User = AuthService(db, settings).create_user(username, password)
        print(f'Created user {user.username} (id {user.id}).')
        if claim_unowned:
            _claim_unowned(db, user)


def claim_unowned(username: str) -> None:
    with session_scope() as db:
        user: Optional[User] = UserRepository(db).get_by_username(normalize_username(username))
        if user is None:
            raise SystemExit(f'No user named {username!r}.')
        _claim_unowned(db, user)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='python -m backend.cli', description='EEG Site account administration')
    commands = parser.add_subparsers(dest='command', required=True)

    create = commands.add_parser('create-user', help='create an account (works even with registration disabled)')
    create.add_argument('username')
    create.add_argument('--claim-unowned', action='store_true', help='also give it every record created before accounts existed')

    claim = commands.add_parser('claim-unowned', help='give every record created before accounts existed to a user')
    claim.add_argument('username')

    args = parser.parse_args(argv)
    try:
        if args.command == 'create-user':
            create_user(args.username, args.claim_unowned)
        elif args.command == 'claim-unowned':
            claim_unowned(args.username)
    except DomainError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    except ValidationError as exc:
        for error in exc.errors():
            print(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
