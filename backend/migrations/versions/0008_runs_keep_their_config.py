"""Runs keep what they ran

A run keeps the spec its worker received (yaml_config) and, for an experiment, the canvas graph
that spec was compiled from (graph: {'nodes', 'edges'}), so editing or deleting the experiment or
benchmark later never changes what its history shows it ran. Runs started before this have
neither: what they ran was never stored.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-01
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0008'
down_revision: Union[str, None] = '0007'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('runs', sa.Column('yaml_config', sa.JSON(), nullable=True))
    op.add_column('runs', sa.Column('graph', sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column('runs', 'graph')
    op.drop_column('runs', 'yaml_config')
