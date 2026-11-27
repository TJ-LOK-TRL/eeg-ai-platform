"""
What every site-experiment script here shares: canvas graph nodes, compiling graphs
to engine specs with the site's own frontend code, and saving and starting them on
the site's run queue as the user, so they appear in the Model Builder's run history
like any run started from the browser.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import text

import backend.main  # noqa: F401  (registers every model)
from backend.core.config import settings
from backend.core.db import session_scope
from backend.modules.auth.models import User
from backend.modules.experiments.models import ExperimentRecord
from backend.modules.runs.schemas import StartExperimentRun
from backend.modules.runs.service import RunService
from backend.modules.runs.validation import RunConfigValidator
from backend.modules.tasks.dependencies import get_task_service
from provenance import engine_commit

COMPILER: Path = Path(__file__).parent / 'compile' / 'compile.cjs'
OWNER_ID: int = 1
VALIDATION_TIMEOUT_SECONDS: int = 600

Json = Dict[str, Any]


def start_node(params: Optional[Json] = None) -> Json:
    """The Start node; in an experiment its params are the experiment's options (its seed)."""
    return {'id': 'start', 'type': 'start', 'position': {'x': -420, 'y': 0}, 'blockType': 'Start', 'params': params or {}}


def ref_node(kind: str, node_id: str, spec: Json, x: int, y: int, **extra: Any) -> Json:
    """A catalogue node (dataset, epoching, evaluator, trainer, encoder, step, classifier) holding {ClassName: params}."""
    (class_name, params), = spec.items()
    return {'id': node_id, 'type': kind, 'position': {'x': x, 'y': y},
            'ref': {'id': node_id, 'className': class_name, 'displayName': class_name, 'params': params, **extra}}


def edges(pairs: List[tuple]) -> List[Json]:
    return [{'id': f'{a}-{b}', 'source': a, 'target': b} for a, b in pairs]


CANVAS_FROM_YAML: Path = Path(__file__).parent / 'compile' / 'canvas_from_yaml.cjs'


def ensure_fragment(name: str, spec_path: Path, context: Json) -> int:
    """The user's saved canvas model called `name`, created from a raw {FragmentModel} spec
    (as pasting it in the Model Editor's YAML panel would) if there is none; its id."""
    with session_scope() as db:
        found = db.execute(text('select id from fragment_models where name = :n and owner_id = :o'), {'n': name, 'o': OWNER_ID}).scalar()
    if found is not None:
        return int(found)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'canvas.json'
        subprocess.run(['node', str(CANVAS_FROM_YAML), str(spec_path), str(out)], check=True)
        graph: Json = json.loads(out.read_text())
    with session_scope() as db:
        return int(db.execute(text('insert into fragment_models (name, nodes, edges, context, is_complete, owner_id) values '
                                   '(:n, cast(:nodes as json), cast(:edges as json), cast(:ctx as json), true, :o) returning id'),
                              {'n': name, 'nodes': json.dumps(graph['nodes']), 'edges': json.dumps(graph['edges']),
                               'ctx': json.dumps(context), 'o': OWNER_ID}).scalar_one())


STAGES: Dict[str, str] = {'recordings': 'Recordings', 'trials': 'Trials', 'split': 'Split'}


def pipeline_stages(preprocessing: Json) -> Dict[str, List[Json]]:
    """A raw preprocessing section's steps by pipeline stage (its epoching step is the experiment's)."""
    trials: Json = preprocessing.get('trials') or {}
    return {'recordings': trials.get('on_recordings') or [], 'trials': trials.get('on_trials') or [],
            'split': preprocessing.get('split') or []}


def ensure_preprocessing(name: str, stages: Dict[str, List[Json]]) -> Json:
    """The user's saved preprocessing pipeline called `name` - the given {Class: params} steps on
    its Recordings, Trials and Split anchors - created if there is none (an existing one must hold
    the same steps); the record {id, name, nodes, edges}."""
    nodes: List[Json] = []
    links: List[tuple] = []
    for row, (stage, label) in enumerate(STAGES.items()):
        nodes.append({'id': stage, 'type': stage, 'position': {'x': -332, 'y': 110 * row}, 'blockType': label, 'params': {}})
        chain: List[str] = [stage]
        for i, step in enumerate(stages.get(stage, [])):
            (class_name, params), = step.items()
            nodes.append({'id': f'{stage}-{i}', 'type': 'block', 'position': {'x': -180 + 200 * i, 'y': 110 * row},
                          'blockType': class_name, 'params': params})
            chain.append(f'{stage}-{i}')
        links += list(zip(chain, chain[1:]))
    steps = lambda graph_nodes: sorted((n['blockType'], json.dumps(n['params'], sort_keys=True)) for n in graph_nodes)
    with session_scope() as db:
        row = db.execute(text('select id, name, nodes, edges from preprocessing_models where name = :n and owner_id = :o'),
                         {'n': name, 'o': OWNER_ID}).first()
        if row is not None:
            if steps(row.nodes) != steps(nodes):
                raise SystemExit(f'The saved pipeline "{name}" holds other steps than this experiment needs.')
            return {'id': row.id, 'name': row.name, 'nodes': row.nodes, 'edges': row.edges}
        new_id = db.execute(text('insert into preprocessing_models (name, nodes, edges, is_complete, owner_id) values '
                                 '(:n, cast(:nodes as json), cast(:edges as json), true, :o) returning id'),
                            {'n': name, 'nodes': json.dumps(nodes), 'edges': json.dumps(edges(links)), 'o': OWNER_ID}).scalar_one()
        return {'id': int(new_id), 'name': name, 'nodes': nodes, 'edges': edges(links)}


def preprocessing_node(pipeline: Json, x: int, y: int) -> Json:
    """The experiment's link to a saved pipeline."""
    return {'id': 'preprocessing', 'type': 'preprocessingRef', 'position': {'x': x, 'y': y}, 'blockType': pipeline['name'],
            'params': {'savedModelId': pipeline['id']}}


def trainer_node(wrapper: Json, x: int, y: int) -> Json:
    """The Trainer node of an NNWrapper spec: its training procedure's TrainerConfig, the procedure
    around it (none for a plain SingleRun, the default) and its test-time adaptations."""
    (procedure, procedure_params), = wrapper['training'].items()
    rest: Json = {key: value for key, value in procedure_params.items() if key != 'config'}
    extra: Json = {}
    if procedure != 'SingleRun' or rest:
        extra['procedure'] = {'className': procedure, 'params': rest}
    if wrapper.get('test_time'):
        extra['testTime'] = wrapper['test_time']
    return ref_node('trainer', 'trainer', procedure_params['config'], x, y, **extra)


def network_experiment_graph(graph_id: int, name: str, config: Json, model: Json, pipeline: Optional[Json]) -> Json:
    """A network experiment's canvas graph from a raw config: its dataset, epoching, evaluator and
    trainer as config says, its pipeline (the config's other preprocessing steps, saved) and the
    given model node in place of config's nn_model. Start -> Dataset -> Model -> Trainer ->
    Evaluator, the Epoching and the pipeline from Start."""
    nodes: List[Json] = [
        start_node({'seed': config['seed']} if 'seed' in config else None),
        ref_node('dataset', 'dataset', config['dataset'], -180, 0),
        ref_node('epoching', 'epoching', config['preprocessing']['trials']['epoching'], -180, 120),
        {**model, 'id': 'model', 'position': {'x': 60, 'y': 0}},
        trainer_node(config['model']['NNWrapper'], 300, 0),
        ref_node('evaluator', 'evaluator', config['evaluation'], 540, 0),
    ]
    links: List[tuple] = [('start', 'dataset'), ('dataset', 'model'), ('model', 'trainer'), ('trainer', 'evaluator'),
                          ('start', 'epoching')]
    if pipeline is not None:
        nodes.append(preprocessing_node(pipeline, -180, 240))
        links.append(('start', 'preprocessing'))
    return {'id': graph_id, 'name': name, 'nodes': nodes, 'edges': edges(links)}


def check_against_config(compiled: Json, config: Json) -> None:
    """A compiled network experiment must be config itself but for the network, a FragmentModel."""
    without_network = lambda spec: {**spec, 'model': {'NNWrapper': {k: v for k, v in spec['model']['NNWrapper'].items() if k != 'nn_model'}}}
    assert without_network(compiled) == without_network(config), (without_network(compiled), without_network(config))
    assert list(compiled['model']['NNWrapper']['nn_model']) == ['FragmentModel'], list(compiled['model']['NNWrapper']['nn_model'])


def saved_fragments(ids: List[int]) -> List[Json]:
    if not ids:
        return []
    with session_scope() as db:
        rows = db.execute(text('select id, name, nodes, edges from fragment_models where id = any(:ids)'), {'ids': ids}).all()
    return [{'id': row.id, 'name': row.name, 'nodes': row.nodes, 'edges': row.edges} for row in rows]


def compile_graphs(graphs: List[Json], fragment_ids: Optional[List[int]] = None,
                   pipelines: Optional[List[Json]] = None) -> Dict[str, Json]:
    """{graph id: {'name', 'error', 'config'}}, compiled as the browser compiles them."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = {name: Path(tmp) / f'{name}.json' for name in ('frag', 'exp', 'pre', 'out')}
        paths['frag'].write_text(json.dumps(saved_fragments(fragment_ids or []), default=str))
        paths['exp'].write_text(json.dumps(graphs))
        paths['pre'].write_text(json.dumps(pipelines or [], default=str))
        subprocess.run(['node', str(COMPILER), *(str(paths[n]) for n in ('frag', 'exp', 'pre', 'out'))], check=True)
        compiled: Dict[str, Json] = json.loads(paths['out'].read_text())
    for graph in graphs:
        error = compiled[str(graph['id'])]['error']
        if error:
            raise SystemExit(f"{graph['name']}: {error}")
    return compiled


def start_runs(graphs: List[Json], compiled: Dict[str, Json]) -> Dict[str, Json]:
    """Saves each graph as the user's experiment and starts it; {graph id: {experiment_id, run_id, task_id}}."""
    started: Dict[str, Json] = {}
    with session_scope() as db:
        user = db.get(User, OWNER_ID)
        tasks = get_task_service()
        runs = RunService(db, tasks, RunConfigValidator(tasks, VALIDATION_TIMEOUT_SECONDS), settings.celery_broker_url)
        for graph in graphs:
            record = ExperimentRecord(name=graph['name'], nodes=graph['nodes'], edges=graph['edges'], owner_id=OWNER_ID)
            db.add(record)
            db.commit()
            run = runs.start(user, StartExperimentRun(kind='experiment', name=graph['name'],
                                                      yaml_config=compiled[str(graph['id'])]['config'], experiment_id=record.id,
                                                      graph={'nodes': graph['nodes'], 'edges': graph['edges']}))
            started[str(graph['id'])] = {'experiment_id': record.id, 'run_id': run.run_id, 'task_id': run.task_id,
                                         'engine_commit': engine_commit()}
            print(f"{graph['name']}: experiment {record.id}, run {run.run_id}")
    return started
