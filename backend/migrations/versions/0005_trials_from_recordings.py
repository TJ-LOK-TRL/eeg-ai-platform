"""experiments read the recordings: a dataset's window, filter and channels move to preprocessing

The engine now makes an experiment's trials from its dataset's recordings
(engine 5b85631 .. 2b01392): the dataset params that only shaped
get_data() (tmin, tmax, fmin, fmax, resample, channel_types, channels) are
errors there, and preprocessing.trials does their work - recording steps,
then one epoching step that cuts the trials, then steps on the trials. The
site splits that the same way: the window is the experiment's Epoching node,
the rest is its preprocessing pipeline's, whose stages are now Recordings,
Trials (after the cut) and Split. Each conversion keeps what the experiment
did:

- the dataset node loses those params; an Epoching node takes the window
  (EventEpoching tmin/tmax). Times: MOABB datasets keep theirs (the cue);
  InnerSpeech's are now relative to its marker at the action onset, 0.5 s
  after the cue, so they move by -0.5 s. Absent params take the class's old
  defaults;
- a MOABB dataset's filter, channels, unit and rate become recording steps,
  as get_data() did them: SelectChannels, ToMicrovolts (get_data() returned
  microvolts), BandpassFilter at the native rate (old default 8-32 Hz),
  Resample from the native rate when it is not the old target. They go into the experiment's pipeline: a copy of
  its linked pipeline with them in Recordings, or a new pipeline of them;
- a pipeline's 'global' anchor (steps on all trials before the split) is
  its 'trials' anchor (steps on the trials once cut), and it gains an empty
  'recordings' anchor;
- the Model Editor's Resample block is SincResample.

The Trainer node keeps its TrainerConfig, which the site now writes into the
NNWrapper's training procedure (SingleRun unless it names another). Only one
of its callbacks may select the model a run ends with: where an early
stopping and a best-model callback were both listed, the early stopping
(listed first) restored its weights, so the best-model callback goes.

There is no way back: downgrading raises.

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-28
"""
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import sqlalchemy as sa
from alembic import op

from backend.migrations.legacy_get_data import MOVED_PARAMS, window_and_recordings

revision: str = '0005'
down_revision: Union[str, Sequence[str], None] = '0004'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

Json = Dict[str, Any]

def _step(class_name: str, params: Json, position: Json, node_id: str) -> Json:
    return {'id': node_id, 'type': 'block', 'position': position, 'blockType': class_name, 'params': params}


# ── Pipelines ────────────────────────────────────────────────────────────────

ANCHORS: Dict[str, Tuple[str, int]] = {'recordings': ('Recordings', 0), 'trials': ('Trials', 160), 'split': ('Split', 320)}


def _anchor(anchor_id: str) -> Json:
    label, row = ANCHORS[anchor_id]
    return {'id': anchor_id, 'type': anchor_id, 'position': {'x': 0, 'y': row}, 'blockType': label, 'params': {}}


def _migrate_pipeline(nodes: List[Json], edges: List[Json]) -> Tuple[List[Json], List[Json]]:
    """'global' becomes 'trials'; a complete pipeline gains a 'recordings' anchor."""
    ids = {node['id'] for node in nodes}
    if 'global' not in ids and 'split' not in ids:
        return nodes, edges   # a group (generic Start)
    new_nodes = [(_anchor('trials') | {'position': node.get('position', {'x': 0, 'y': 160})}) if node['id'] == 'global' else node for node in nodes]
    if 'trials' not in {node['id'] for node in new_nodes}:
        new_nodes.append(_anchor('trials'))
    if 'split' not in ids:
        new_nodes.append(_anchor('split'))
    if 'recordings' not in ids:
        new_nodes.append(_anchor('recordings') | {'position': {'x': 0, 'y': -160}})
    new_edges = [{**edge, 'source': 'trials' if edge['source'] == 'global' else edge['source'],
                  'id': str(edge['id']).replace('global', 'trials')} for edge in edges]
    return new_nodes, new_edges


def _with_recordings(nodes: List[Json], edges: List[Json], steps: List[Tuple[str, Json]], tag: str) -> Tuple[List[Json], List[Json]]:
    """A pipeline's graph with `steps` chained from its Recordings anchor."""
    new_nodes, new_edges = list(nodes), list(edges)
    previous = 'recordings'
    for index, (class_name, params) in enumerate(steps):
        node_id = f'step-{tag}-{index}'
        new_nodes.append(_step(class_name, params, {'x': 260 * (index + 1), 'y': -160}, node_id))
        new_edges.append({'id': f'e-{previous}-{node_id}', 'source': previous, 'target': node_id})
        previous = node_id
    return new_nodes, new_edges


def _steps_label(steps: List[Tuple[str, Json]]) -> str:
    parts: List[str] = []
    for class_name, params in steps:
        if class_name == 'SelectChannels':
            parts.append('+'.join(params.get('types') or params.get('channels') or []))
        elif class_name == 'BandpassFilter':
            parts.append(f"{params['l_freq']:g}-{params['h_freq']:g} Hz")
        elif class_name == 'Resample':
            parts.append(f"{params['sfreq_out']:g} Hz")
    return ', '.join(parts)


# ── Experiments ──────────────────────────────────────────────────────────────

def _one_model_selector(trainer: Json) -> Json:
    """A Trainer node's callbacks without a BestModelCallback that an EarlyStoppingCallback makes redundant."""
    ref: Json = trainer['ref']
    callbacks: List[Json] = list((ref.get('params') or {}).get('callbacks') or [])
    names = [next(iter(callback)) for callback in callbacks if isinstance(callback, dict) and callback]
    if 'EarlyStoppingCallback' not in names or 'BestModelCallback' not in names:
        return trainer
    kept = [callback for callback in callbacks if next(iter(callback), None) != 'BestModelCallback']
    return {**trainer, 'ref': {**ref, 'params': {**ref['params'], 'callbacks': kept}}}


def _migrate_experiment(nodes: List[Json], edges: List[Json], pipeline_for) -> Tuple[List[Json], List[Json]]:
    """pipeline_for(linked pipeline id or None, recording steps) -> (pipeline id, name)."""
    new_nodes: List[Json] = []
    new_edges = list(edges)
    recording_steps: List[Tuple[str, Json]] = []
    for node in nodes:
        if node.get('type') == 'trainer':
            new_nodes.append(_one_model_selector(node))
            continue
        if node.get('type') != 'dataset':
            new_nodes.append(node)
            continue
        ref: Json = dict(node['ref'])
        params: Json = dict(ref.get('params') or {})
        moved: Json = {key: params.pop(key) for key in MOVED_PARAMS if key in params}
        window, steps = window_and_recordings(str(ref['className']), moved)
        recording_steps = steps
        new_nodes.append({**node, 'ref': {**ref, 'params': params}})
        epoching_id = f"epoching-{node['id']}"
        position = node.get('position') or {'x': 0, 'y': 0}
        new_nodes.append({
            'id': epoching_id, 'type': 'epoching', 'position': {'x': position['x'], 'y': position['y'] + 90},
            'ref': {'id': epoching_id, 'className': 'EventEpoching', 'displayName': 'EventEpoching', 'params': window},
        })
        # Active exactly when its dataset is: from Start, as the dataset.
        if any(edge['target'] == node['id'] for edge in edges):
            new_edges.append({'id': f'start-{epoching_id}', 'source': 'start', 'target': epoching_id})

    if recording_steps:
        refs = [node for node in new_nodes if node.get('type') == 'preprocessingRef']
        linked: Optional[int] = int(refs[0]['params']['savedModelId']) if refs else None
        pipeline_id, pipeline_name = pipeline_for(linked, recording_steps)
        if refs:
            refs[0]['params'] = {**refs[0]['params'], 'savedModelId': pipeline_id}
            refs[0]['blockType'] = pipeline_name
        else:
            dataset = next(node for node in new_nodes if node.get('type') == 'dataset')
            ref_id = f"preprocessing-{dataset['id']}"
            at = dataset.get('position') or {'x': 0, 'y': 0}
            new_nodes.append({'id': ref_id, 'type': 'preprocessingRef', 'position': {'x': at['x'], 'y': at['y'] + 180},
                              'blockType': pipeline_name, 'params': {'savedModelId': pipeline_id}})
            new_edges.append({'id': f'start-{ref_id}', 'source': 'start', 'target': ref_id})
    return new_nodes, new_edges


def upgrade() -> None:
    connection = op.get_bind()
    pipelines = sa.table('preprocessing_models', sa.column('id', sa.Integer), sa.column('name', sa.String), sa.column('nodes', sa.JSON),
                         sa.column('edges', sa.JSON), sa.column('is_complete', sa.Boolean), sa.column('owner_id', sa.Integer))
    experiments = sa.table('experiment_models', sa.column('id', sa.Integer), sa.column('nodes', sa.JSON), sa.column('edges', sa.JSON),
                           sa.column('owner_id', sa.Integer))
    fragments = sa.table('fragment_models', sa.column('id', sa.Integer), sa.column('nodes', sa.JSON))

    for row in connection.execute(sa.select(fragments.c.id, fragments.c.nodes)).all():
        if any(node.get('blockType') == 'Resample' for node in row.nodes):
            nodes = [{**node, 'blockType': 'SincResample'} if node.get('blockType') == 'Resample' else node for node in row.nodes]
            connection.execute(fragments.update().where(fragments.c.id == row.id).values(nodes=nodes))

    saved: Dict[int, Json] = {}
    for row in connection.execute(sa.select(pipelines.c.id, pipelines.c.name, pipelines.c.nodes, pipelines.c.edges, pipelines.c.owner_id)).all():
        nodes, edges = _migrate_pipeline(row.nodes, row.edges)
        connection.execute(pipelines.update().where(pipelines.c.id == row.id).values(nodes=nodes, edges=edges))
        saved[row.id] = {'name': row.name, 'nodes': nodes, 'edges': edges, 'owner_id': row.owner_id}

    created: Dict[str, Tuple[int, str]] = {}

    def pipeline_for(owner_id: Optional[int]):
        def make(linked: Optional[int], steps: List[Tuple[str, Json]]) -> Tuple[int, str]:
            key = json.dumps([linked, steps, owner_id], sort_keys=True)
            if key not in created:
                base = saved[linked] if linked is not None else {'name': None, 'nodes': [_anchor(a) for a in ANCHORS], 'edges': []}
                nodes, edges = _with_recordings(base['nodes'], base['edges'], steps, str(len(created)))
                label = _steps_label(steps)
                name = f"{base['name']} ({label})" if base['name'] else f'Recordings: {label}'
                new_id = connection.execute(
                    pipelines.insert().values(name=name, nodes=nodes, edges=edges, is_complete=True, owner_id=owner_id).returning(pipelines.c.id)
                ).scalar_one()
                created[key] = (int(new_id), name)
            return created[key]
        return make

    for row in connection.execute(sa.select(experiments.c.id, experiments.c.nodes, experiments.c.edges, experiments.c.owner_id)).all():
        nodes, edges = _migrate_experiment(row.nodes, row.edges, pipeline_for(row.owner_id))
        connection.execute(experiments.update().where(experiments.c.id == row.id).values(nodes=nodes, edges=edges))


def downgrade() -> None:
    raise NotImplementedError('0005 moves saved graphs to the recordings path and cannot be undone; restore a backup instead.')
