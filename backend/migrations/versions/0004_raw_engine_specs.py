"""saved graphs hold the engine's raw specs, now the only form its YAML takes

The engine dropped its YAML shorthands (engine d1a6824 and after): an
experiment's model is a raw ObjectBuilder spec, and so is every block. The
site now writes that form directly from each node's own data, so the data
saved in the nodes changes - each conversion keeps what the model did:

- a torch layer block: LayerBlock {cls: Conv1d} -> {layer_cls: '<Conv1d>'};
- fragment blocks renamed in the engine get their Auto* name;
- the trainer node is TrainerConfig itself: the shorthand's own defaults
  (150 epochs, l2 1e-4, label smoothing 0.1, early stopping patience 30,
  log every 50 epochs) are written out, and callbacks become the raw list
  of {CallbackClass: {kwargs}};
- an encoder node records its HParams class (the engine's, as of today);
- a classical selector is a step node of its engine class (SelectKBest ->
  KBestSelector, score -> score_func, k 100 unless given), and the
  StandardScaling the shorthand always ran first is a step node of its own,
  inserted on every edge leaving an encoder;
- the classifier's search ({cv: n} / {holdout: f}, default {cv: 5, seed: 42}
  when anything is searched) becomes its PipelineClassifier cv.

There is no way back: downgrading raises.

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-14
"""
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import sqlalchemy as sa
from alembic import op

revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

Json = Dict[str, Any]

AUTO_RENAMED_BLOCKS = frozenset({
    'ConvBlock', 'TCNBlock', 'TransformerBlock', 'ConformerBlock', 'PerformerBlock',
    'LlamaTransformerBlock', 'EEGEncoderConvBlock', 'FrequencyAwareConvBlock', 'Chomp1d',
})

# The old trainer shorthand's defaults (TrainerYamlLoader._DEFAULTS) and its
# callback keys, in the order it added them.
OLD_TRAINER_DEFAULTS: Json = {'lr': 1e-3, 'n_epochs': 150, 'l2_scale': 1e-4, 'loss_scale': 1.0, 'label_smoothing': 0.1}
OLD_CALLBACK_SHORTHAND: Dict[str, Tuple[str, str]] = {
    'log_every_n_epochs': ('LoggerCallback', 'every_n_epochs'),
    'early_stopping_patience': ('EarlyStoppingCallback', 'patience'),
}
OLD_CALLBACK_DEFAULTS: Json = {'log_every_n_epochs': 50, 'early_stopping_patience': 30}
CALLBACK_CLASSES: Dict[str, str] = {
    'logger': 'LoggerCallback', 'early_stopping': 'EarlyStoppingCallback', 'best_model': 'BestModelCallback',
    'checkpoint': 'CheckpointCallback', 'augmentation': 'AugmentationCallback',
}

# An encoder's HParams class is <Name without 'Encoder'>HParams, except these.
ENCODER_HPARAMS_EXCEPTIONS: Dict[str, str] = {
    'IdentityEncoder': 'BaseHParams',
    'WaveletScatteringEncoder': 'WaveletScatteringV1HParams',
    'WaveletScatteringEncoderV1': 'WaveletScatteringV1HParams',
    'WaveletScatteringEncoderV2': 'WaveletScatteringV2HParams',
    'WaveletScatteringEncoderV3': 'WaveletScatteringV3HParams',
}

SELECTOR_CLASSES: Dict[str, str] = {'SelectKBest': 'KBestSelector', 'kbest': 'KBestSelector', 'MRMR': 'MRMRSelector', 'mrmr': 'MRMRSelector'}
SELECTOR_SCORE_PARAM: Dict[str, str] = {'KBestSelector': 'score_func'}
DEFAULT_SELECTOR_K = 100
DEFAULT_SEARCH: Json = {'cv': 5, 'seed': 42}


def _block_params(block_type: str, params: Json) -> Tuple[str, Json]:
    if block_type == 'LayerBlock' and 'cls' in params:
        params = {('layer_cls' if key == 'cls' else key): (f'<{value}>' if key == 'cls' else value) for key, value in params.items()}
    return (f'Auto{block_type}' if block_type in AUTO_RENAMED_BLOCKS else block_type), params


def _migrate_block_node(node: Json) -> Json:
    if node.get('type') != 'block':
        return node
    block_type, params = _block_params(str(node.get('blockType')), dict(node.get('params') or {}))
    return {**node, 'blockType': block_type, 'params': params}


def _trainer_params(params: Json) -> Json:
    params = dict(params)
    explicit: Optional[Json] = params.pop('callbacks', None)
    shorthand: Json = {key: params.pop(key) for key in OLD_CALLBACK_SHORTHAND if key in params}
    source: Json = {**OLD_CALLBACK_DEFAULTS, **shorthand} if explicit is None else shorthand
    callbacks: List[Json] = [
        {class_name: {param: value}}
        for key, (class_name, param) in OLD_CALLBACK_SHORTHAND.items()
        if (value := source.get(key)) is not None
    ]
    callbacks += [{CALLBACK_CLASSES.get(name, name): dict(kwargs or {})} for name, kwargs in (explicit or {}).items()]
    return {**OLD_TRAINER_DEFAULTS, **params, 'callbacks': callbacks}


def _cv(search: Json) -> Json:
    seed = search.get('seed', DEFAULT_SEARCH['seed'])
    if 'holdout' in search:
        pipeline: Json = {'cv': {'StratifiedHoldout': {'test_size': search['holdout'], 'seed': seed}}}
        return {**pipeline, 'refit': False} if search.get('refit') is False else pipeline
    return {'cv': {'StratifiedFolds': {'n_splits': search.get('cv', DEFAULT_SEARCH['cv']), 'shuffle': True, 'seed': seed}}}


def _migrate_ref(node: Json, searched: bool) -> Json:
    kind = node.get('type')
    ref: Json = dict(node.get('ref') or {})
    params: Json = dict(ref.get('params') or {})
    if kind == 'trainer':
        ref.update(className='TrainerConfig', params=_trainer_params(params))
    elif kind == 'encoder':
        name = str(ref.get('className'))
        ref['hparams'] = ENCODER_HPARAMS_EXCEPTIONS.get(name, name.removesuffix('Encoder') + 'HParams')
    elif kind == 'selector':
        class_name = SELECTOR_CLASSES.get(str(ref.get('className')), str(ref.get('className')))
        score = SELECTOR_SCORE_PARAM.get(class_name)
        rename = (lambda values: {(score if key == 'score' and score else key): value for key, value in values.items()})
        grid: Json = rename(dict(ref.get('grid') or {}))
        params = rename(params)
        if 'k' not in params and 'k' not in grid:
            params['k'] = DEFAULT_SELECTOR_K
        ref.update(className=class_name, displayName=class_name, params=params)
        if grid:
            ref['grid'] = grid
        node = {**node, 'type': 'step'}
    elif kind == 'classifier':
        search: Optional[Json] = ref.pop('search', None)
        if searched:
            ref['pipeline'] = _cv(search or DEFAULT_SEARCH)
    return {**node, 'ref': ref}


def _scaling_node(position: Json) -> Json:
    node_id = f'step-{uuid.uuid4().hex[:8]}'
    ref: Json = {'id': node_id, 'className': 'StandardScaling', 'displayName': 'StandardScaling', 'params': {}}
    return {'id': node_id, 'type': 'step', 'position': position, 'ref': ref}


def _migrate_experiment(nodes: List[Json], edges: List[Json]) -> Tuple[List[Json], List[Json]]:
    searched = any((node.get('ref') or {}).get('grid') for node in nodes if node.get('type') in ('selector', 'classifier'))
    by_id = {node['id']: node for node in nodes}
    new_nodes = [_migrate_ref(node, searched) if 'ref' in node else _migrate_block_node(node) for node in nodes]
    new_edges: List[Json] = []
    for edge in edges:
        source, target = by_id.get(edge['source']), by_id.get(edge['target'])
        if source and target and source.get('type') == 'encoder' and target.get('type') in ('selector', 'classifier'):
            at, to = source.get('position') or {'x': 0, 'y': 0}, target.get('position') or {'x': 0, 'y': 0}
            scaling = _scaling_node({'x': (at['x'] + to['x']) / 2, 'y': (at['y'] + to['y']) / 2 + 80})
            new_nodes.append(scaling)
            new_edges += [
                {'id': f"{edge['source']}-{scaling['id']}", 'source': edge['source'], 'target': scaling['id']},
                {'id': f"{scaling['id']}-{edge['target']}", 'source': scaling['id'], 'target': edge['target']},
            ]
        else:
            new_edges.append(edge)
    return new_nodes, new_edges


def upgrade() -> None:
    connection = op.get_bind()
    fragments = sa.table('fragment_models', sa.column('id', sa.Integer), sa.column('nodes', sa.JSON))
    for row in connection.execute(sa.select(fragments.c.id, fragments.c.nodes)).all():
        nodes = [_migrate_block_node(node) for node in row.nodes]
        connection.execute(fragments.update().where(fragments.c.id == row.id).values(nodes=nodes))

    experiments = sa.table('experiment_models', sa.column('id', sa.Integer), sa.column('nodes', sa.JSON), sa.column('edges', sa.JSON))
    for row in connection.execute(sa.select(experiments.c.id, experiments.c.nodes, experiments.c.edges)).all():
        nodes, edges = _migrate_experiment(row.nodes, row.edges)
        connection.execute(experiments.update().where(experiments.c.id == row.id).values(nodes=nodes, edges=edges))


def downgrade() -> None:
    raise NotImplementedError('0004 rewrites saved graphs into the raw engine form and cannot be undone; restore a backup instead.')
