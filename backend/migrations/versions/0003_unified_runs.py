"""one `runs` table for experiment and benchmark runs, with owner and lifecycle columns

Replaces training_runs + benchmark_runs (copied over, then dropped). Runs
that were still 'running' under the old lazy bookkeeping can't be verified
anymore and become 'interrupted'. Like documents, existing runs get no owner
until claimed (see 0002).

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-09
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0003'
down_revision: Union[str, Sequence[str], None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'runs',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('task_id', sa.String(64), nullable=False),
        sa.Column('kind', sa.String(20), nullable=False),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('status', sa.String(20), nullable=False),
        sa.Column('experiment_id', sa.Integer(), sa.ForeignKey('experiment_models.id', ondelete='SET NULL', name='runs_experiment_id_fkey'), nullable=True),
        sa.Column('benchmark_id', sa.Integer(), sa.ForeignKey('benchmark_configs.id', ondelete='SET NULL', name='runs_benchmark_id_fkey'), nullable=True),
        sa.Column('results', sa.JSON(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('owner_id', sa.Integer(), sa.ForeignKey('users.id', ondelete='CASCADE', name='runs_owner_id_fkey'), nullable=True),
    )
    op.create_index('ix_runs_task_id', 'runs', ['task_id'], unique=True)
    op.create_index('ix_runs_kind', 'runs', ['kind'])
    op.create_index('ix_runs_status', 'runs', ['status'])
    op.create_index('ix_runs_owner_id', 'runs', ['owner_id'])

    op.execute("""
        INSERT INTO runs (task_id, kind, name, status, experiment_id, results, error_message, created_at, finished_at)
        SELECT task_id, 'experiment', experiment_name,
               CASE WHEN status = 'running' THEN 'interrupted' ELSE status END,
               experiment_model_id, results, error_message, created_at,
               CASE WHEN status = 'running' THEN now() ELSE finished_at END
        FROM training_runs ORDER BY id
    """)
    op.execute("""
        INSERT INTO runs (task_id, kind, name, status, benchmark_id, results, error_message, created_at, finished_at)
        SELECT task_id, 'benchmark', benchmark_name,
               CASE WHEN status = 'running' THEN 'interrupted' ELSE status END,
               benchmark_config_id, results, error_message, created_at,
               CASE WHEN status = 'running' THEN now() ELSE finished_at END
        FROM benchmark_runs ORDER BY id
    """)
    op.drop_table('training_runs')
    op.drop_table('benchmark_runs')


def downgrade() -> None:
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
    # The old tables only knew running/done/error/cancelled.
    status_sql: str = "CASE WHEN status IN ('queued', 'interrupted') THEN 'error' ELSE status END"
    op.execute(f"""
        INSERT INTO training_runs (task_id, experiment_model_id, experiment_name, status, results, error_message, created_at, finished_at)
        SELECT task_id, experiment_id, name, {status_sql}, results, error_message, created_at, finished_at
        FROM runs WHERE kind = 'experiment' ORDER BY id
    """)
    op.execute(f"""
        INSERT INTO benchmark_runs (task_id, benchmark_config_id, benchmark_name, status, results, error_message, created_at, finished_at)
        SELECT task_id, benchmark_id, name, {status_sql}, results, error_message, created_at, finished_at
        FROM runs WHERE kind = 'benchmark' ORDER BY id
    """)
    op.drop_table('runs')
