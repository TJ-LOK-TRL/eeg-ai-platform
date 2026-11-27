"""benchmarks hold the engine's raw sections: datasets with their preprocessing, models as specs

The engine's benchmark is now the experiment's sections in a matrix (engine 74dfcd7): one
evaluation spec, datasets as {name, dataset, preprocessing} and models as {name, model, resource,
split, datasets}, the model a raw spec. Its shorthand forms (a method name for the evaluation, an
encoder/classifier or arch/trainer pair for a model, the get_data() params of a dataset) are
gone. A saved benchmark now holds those sections as they are, each entry with the page's id and
the experiment it was taken from (none for these). Each conversion keeps what the benchmark did,
as the engine's old expander did it:

- eval -> evaluation: the method's evaluator with the fields it read (the page's old defaults
  for the missing ones);
- a dataset: its get_data() params become the recording steps and EventEpoching window of
  legacy_get_data, its 'preprocessing' (once, on all trials) the trials' on_trials and its split
  pipeline the split;
- a classical model: EncoderClassifierWrapper, the encoder with $specs and its HParams, the
  classifier inside a PipelineClassifier after a StandardScaling step (the shorthand always
  standardised), its listed values a param_grid on 'clf'; resource cpu;
- a network: NNWrapper with the class and its HParams, a SingleRun of the TrainerConfig with the
  shorthand's defaults written out (early stopping patience 30, log every 50 epochs, ...), its
  split pipeline the model's split; resource gpu.

There is no way back: downgrading raises.

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-28
"""
from typing import Any, Dict, List, Optional, Sequence, Union

import sqlalchemy as sa
from alembic import op

from backend.migrations.legacy_get_data import MOVED_PARAMS, window_and_recordings

revision: str = '0006'
down_revision: Union[str, Sequence[str], None] = '0005'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

Json = Dict[str, Any]

# The page's old evaluation defaults, and the fields each method's evaluator read.
OLD_EVAL_DEFAULTS: Json = {'n_splits': 5, 'test_ratio': 0.2, 'validation_ratio': 0.2, 'random_state': 42,
                           'train_session': '0train', 'test_session': '1test', 'apply_scaling': False}
OLD_TRAINER_DEFAULTS: Json = {'lr': 1e-3, 'n_epochs': 150, 'l2_scale': 1e-4, 'loss_scale': 1.0, 'label_smoothing': 0.1,
                              'early_stopping_patience': 30, 'log_every_n_epochs': 50}
# An encoder's HParams class is <Name without 'Encoder'>HParams and a network's <Name without
# 'Model'>HParams, except these.
HPARAMS_EXCEPTIONS: Dict[str, str] = {'IdentityEncoder': 'BaseHParams'}


def _evaluation(old: Json) -> Json:
    cfg: Json = {**OLD_EVAL_DEFAULTS, **old}
    method: str = cfg.get('method', 'intra_subject_fixed_split')
    if method == 'intra_subject_kfold':
        return {'IntraSubjectKFoldEvaluator': {k: cfg[k] for k in ('n_splits', 'validation_ratio', 'random_state')}}
    if method == 'intra_subject_fixed_split':
        return {'IntraSubjectFixedEvaluator': {k: cfg[k] for k in ('test_ratio', 'validation_ratio', 'random_state')}}
    if method == 'cross_subject':
        return {'CrossSubjectEvaluator': {'validation_ratio': cfg['validation_ratio']}}
    if method == 'session_split':
        return {'SessionSplitEvaluator': {'train_sessions': [cfg['train_session']], 'test_sessions': [cfg['test_session']],
                                          'validation_ratio': cfg['validation_ratio'], 'apply_scaling': cfg['apply_scaling']}}
    raise NotImplementedError(f'0006 does not know the evaluation method {method!r}.')


def _steps(entries: Optional[List[Json]]) -> List[Json]:
    """The page's step rows ({id, className, params}) as {Class: params}."""
    return [{entry['className']: entry.get('params') or {}} for entry in entries or []]


def _dataset(old: Json) -> Json:
    class_name: str = old['className']
    params: Json = dict(old.get('params') or {})
    moved: Json = {key: params.pop(key) for key in MOVED_PARAMS if key in params}
    window, recording_steps = window_and_recordings(class_name, moved)
    trials: Json = {}
    if recording_steps:
        trials['on_recordings'] = [{step: step_params} for step, step_params in recording_steps]
    trials['epoching'] = {'EventEpoching': window}
    if old.get('preprocessing'):
        trials['on_trials'] = _steps(old['preprocessing'])
    preprocessing: Json = {'trials': trials}
    if old.get('splitPipeline'):
        preprocessing['split'] = _steps(old['splitPipeline'])
    return {'id': old['id'], 'name': class_name, 'dataset': {class_name: params}, 'preprocessing': preprocessing, 'source': None}


def _hparams(class_name: str, suffix: str) -> str:
    return HPARAMS_EXCEPTIONS.get(class_name, class_name.removesuffix(suffix) + 'HParams')


def _trainer(old: Json) -> Json:
    cfg: Json = {**OLD_TRAINER_DEFAULTS, **old}
    callbacks: List[Json] = [{'LoggerCallback': {'every_n_epochs': int(cfg.pop('log_every_n_epochs'))}},
                             {'EarlyStoppingCallback': {'patience': int(cfg.pop('early_stopping_patience'))}}]
    return {'TrainerConfig': {**cfg, 'callbacks': callbacks}}


def _model(old: Json) -> Json:
    entry: Json = {'id': old['id'], 'name': old['name'], 'datasets': None, 'source': None}
    if old['kind'] == 'classical':
        encoder: Json = old['encoder']
        classifier: Json = old['classifier']
        if old.get('selector'):
            raise NotImplementedError('0006 does not convert a benchmark model with a selector.')
        grid: Json = {f'clf__{key}': value if isinstance(value, list) else [value]
                      for key, value in (classifier.get('params') or {}).items()}
        model: Json = {'EncoderClassifierWrapper': {
            'encoder': {encoder['className']: {'specs': '$specs', 'hparams': {_hparams(encoder['className'], 'Encoder'): encoder.get('params') or {}}}},
            'classifier': {'PipelineClassifier': {'classifier': {classifier['className']: {}}, 'steps': [{'StandardScaling': {}}],
                                                  'param_grid': grid or None}},
        }}
        return {**entry, 'model': model, 'resource': 'cpu', 'split': []}
    if old.get('source') != 'framework':
        raise NotImplementedError(f"0006 does not convert a benchmark network from {old.get('source')!r}.")
    class_name: str = old['className']
    model = {'NNWrapper': {
        'nn_model': {class_name: {'specs': '$specs', 'hparams': {_hparams(class_name, 'Model'): old.get('params') or {}}}},
        'training': {'SingleRun': {'config': _trainer(old.get('trainerParams') or {})}},
    }}
    return {**entry, 'model': model, 'resource': 'gpu', 'split': _steps(old.get('splitPipeline'))}


def upgrade() -> None:
    op.alter_column('benchmark_configs', 'eval', new_column_name='evaluation')
    connection = op.get_bind()
    benchmarks = sa.table('benchmark_configs', sa.column('id', sa.Integer), sa.column('datasets', sa.JSON),
                          sa.column('models', sa.JSON), sa.column('evaluation', sa.JSON))
    for row in connection.execute(sa.select(benchmarks.c.id, benchmarks.c.datasets, benchmarks.c.models, benchmarks.c.evaluation)).all():
        connection.execute(benchmarks.update().where(benchmarks.c.id == row.id).values(
            datasets=[_dataset(entry) for entry in row.datasets],
            models=[_model(entry) for entry in row.models],
            evaluation=_evaluation(row.evaluation),
        ))


def downgrade() -> None:
    raise NotImplementedError('0006 turns saved benchmarks into raw engine sections and cannot be undone; restore a backup instead.')
