from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.core.config import settings

# pool_pre_ping: a connection dropped while idle (Postgres restart, network
# blip) is replaced transparently instead of failing the next request.
engine: Engine = create_engine(settings.database_url, pool_pre_ping=True)
SessionLocal: sessionmaker[Session] = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    # Deterministic constraint/index names (what migrations refer to them by),
    # matching what Postgres/SQLAlchemy already named the original tables'.
    metadata = MetaData(naming_convention={
        'ix': 'ix_%(column_0_label)s',
        'uq': '%(table_name)s_%(column_0_name)s_key',
        'fk': '%(table_name)s_%(column_0_name)s_fkey',
        'pk': '%(table_name)s_pkey',
    })


def get_db() -> Iterator[Session]:
    """Per-request session (FastAPI dependency)."""
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Session for work outside a request (background jobs, CLI, WebSockets)."""
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
