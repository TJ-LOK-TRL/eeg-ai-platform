"""baseline: the schema as it stood before migrations (created by create_all)

An existing database already has these tables - mark it as being at this
revision with `alembic stamp 0001` instead of running it. A fresh database
runs it like any other migration.

Revision ID: 0001
Revises:
Create Date: 2026-10-09
"""
from typing import List, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0001'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _timestamps() -> List[sa.Column]:
    return [
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        'fragment_models',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('nodes', sa.JSON(), nullable=False),
        sa.Column('edges', sa.JSON(), nullable=False),
        sa.Column('context', sa.JSON(), nullable=False),
        *_timestamps(),
        sa.Column('is_complete', sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.create_table(
        'preprocessing_models',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('nodes', sa.JSON(), nullable=False),
        sa.Column('edges', sa.JSON(), nullable=False),
        sa.Column('is_complete', sa.Boolean(), nullable=False),
        *_timestamps(),
    )
    op.create_table(
        'experiment_models',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('nodes', sa.JSON(), nullable=False),
        sa.Column('edges', sa.JSON(), nullable=False),
        *_timestamps(),
    )
    op.create_table(
        'benchmark_configs',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('datasets', sa.JSON(), nullable=False),
        sa.Column('models', sa.JSON(), nullable=False),
        sa.Column('eval', sa.JSON(), nullable=False),
        sa.Column('seeds', sa.JSON(), nullable=False),
        sa.Column('output_dir', sa.String(500), nullable=False),
        sa.Column('skip_errors', sa.Boolean(), nullable=False),
        sa.Column('verbose', sa.Integer(), nullable=False),
        *_timestamps(),
        sa.Column('parallel', sa.JSON(), nullable=True),
    )
    op.create_table(
        'training_runs',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('task_id', sa.String(64), nullable=False),
        sa.Column('experiment_model_id', sa.Integer(), sa.ForeignKey('experiment_models.id', ondelete='SET NULL'), nullable=True),
        sa.Column('experiment_name', sa.String(200), nullable=False),
        sa.Column('status', sa.String(20), nullable=False),
        sa.Column('results', sa.JSON(), nullable=True),
        sa.Column('error_message', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index('ix_training_runs_task_id', 'training_runs', ['task_id'], unique=True)
    op.create_table(
        'benchmark_runs',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('task_id', sa.String(64), nullable=False),
        sa.Column('benchmark_config_id', sa.Integer(), sa.ForeignKey('benchmark_configs.id', ondelete='SET NULL'), nullable=True),
        sa.Column('benchmark_name', sa.String(200), nullable=False),
        sa.Column('status', sa.String(20), nullable=False),
        sa.Column('results', sa.JSON(), nullable=True),
        sa.Column('error_message', sa.String(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index('ix_benchmark_runs_task_id', 'benchmark_runs', ['task_id'], unique=True)


def downgrade() -> None:
    op.drop_table('benchmark_runs')
    op.drop_table('training_runs')
    op.drop_table('benchmark_configs')
    op.drop_table('experiment_models')
    op.drop_table('preprocessing_models')
    op.drop_table('fragment_models')
