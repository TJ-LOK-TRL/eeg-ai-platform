"""accounts (users, sessions) and an owner on every saved document

Existing documents get no owner (NULL) and so are visible to nobody until
assigned: `python -m backend.cli create-user <name> --claim-unowned`.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-09
"""
from typing import Sequence, Tuple, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0002'
down_revision: Union[str, Sequence[str], None] = '0001'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_DOCUMENT_TABLES: Tuple[str, ...] = ('fragment_models', 'preprocessing_models', 'experiment_models', 'benchmark_configs')


def upgrade() -> None:
    op.create_table(
        'users',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('username', sa.String(64), nullable=False),
        sa.Column('password_hash', sa.String(255), nullable=False),
        sa.Column('is_active', sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index('ix_users_username', 'users', ['username'], unique=True)

    op.create_table(
        'user_sessions',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id', ondelete='CASCADE', name='user_sessions_user_id_fkey'), nullable=False),
        sa.Column('token_hash', sa.String(64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint('token_hash', name='user_sessions_token_hash_key'),
    )
    op.create_index('ix_user_sessions_user_id', 'user_sessions', ['user_id'])
    op.create_index('ix_user_sessions_expires_at', 'user_sessions', ['expires_at'])

    for table in _DOCUMENT_TABLES:
        op.add_column(table, sa.Column('owner_id', sa.Integer(), nullable=True))
        op.create_foreign_key(f'{table}_owner_id_fkey', table, 'users', ['owner_id'], ['id'], ondelete='CASCADE')
        op.create_index(f'ix_{table}_owner_id', table, ['owner_id'])


def downgrade() -> None:
    for table in _DOCUMENT_TABLES:
        op.drop_index(f'ix_{table}_owner_id', table_name=table)
        op.drop_constraint(f'{table}_owner_id_fkey', table, type_='foreignkey')
        op.drop_column(table, 'owner_id')
    op.drop_table('user_sessions')
    op.drop_table('users')
