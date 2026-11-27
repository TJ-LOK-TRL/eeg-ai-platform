"""RetrainOnValidation has one target: its 'target' option goes

The engine's RetrainOnValidation (engine 04022cb) no longer takes 'target': its second run
always stops at the restored model's eval-mode loss on the training trials (the old
target: eval), and the YAML checker rejects the option. A saved experiment's Trainer node holds
the procedure's options (ref.procedure.params), a saved benchmark's models their raw specs;
'target' leaves both. A run that chose target: logged now runs with the one target left.

There is no way back: downgrading raises.

Revision ID: 0007
Revises: 0006
Create Date: 2026-10-28
"""
from typing import Any, Dict, List, Optional, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0007'
down_revision: Union[str, None] = '0006'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

Json = Dict[str, Any]


def _without_target(spec: Any) -> Any:
    """spec with 'target' taken from every RetrainOnValidation's options in it."""
    if isinstance(spec, list):
        return [_without_target(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    return {key: ({k: _without_target(v) for k, v in value.items() if k != 'target'}
                  if key == 'RetrainOnValidation' and isinstance(value, dict) else _without_target(value))
            for key, value in spec.items()}


def _trainer_node(node: Json) -> Json:
    procedure: Optional[Json] = (node.get('ref') or {}).get('procedure')
    if node.get('type') != 'trainer' or not procedure or procedure.get('className') != 'RetrainOnValidation':
        return node
    params: Json = {k: v for k, v in (procedure.get('params') or {}).items() if k != 'target'}
    return {**node, 'ref': {**node['ref'], 'procedure': {**procedure, 'params': params}}}


def upgrade() -> None:
    connection = op.get_bind()
    experiments = sa.table('experiment_models', sa.column('id', sa.Integer), sa.column('nodes', sa.JSON))
    benchmarks = sa.table('benchmark_configs', sa.column('id', sa.Integer), sa.column('models', sa.JSON))
    for row in connection.execute(sa.select(experiments.c.id, experiments.c.nodes)).all():
        nodes: List[Json] = [_trainer_node(node) for node in row.nodes]
        if nodes != row.nodes:
            connection.execute(experiments.update().where(experiments.c.id == row.id).values(nodes=nodes))
    for row in connection.execute(sa.select(benchmarks.c.id, benchmarks.c.models)).all():
        models: List[Json] = _without_target(row.models)
        if models != row.models:
            connection.execute(benchmarks.update().where(benchmarks.c.id == row.id).values(models=models))


def downgrade() -> None:
    raise NotImplementedError('0007 drops the RetrainOnValidation target option, which the engine no longer has; restore a backup instead.')
