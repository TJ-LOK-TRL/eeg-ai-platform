"""
The motor imagery experiments of paper/experiments/motor_imagery, built as site
experiments: a canvas graph per model (dataset, evaluator, the network as the
saved canvas model, trainer), compiled to an engine spec by the site's own
frontend code, saved for the user and started on the site's run queue, so they
appear in the Model Builder's run history like any run started from the browser.

The dataset, epoching, evaluator and trainer (training procedure, test-time
adaptation) of each graph are those of the model's config, and its other
preprocessing steps a saved pipeline; the network is the canvas model that the
equivalence test (paper/experiments/equivalence) shows bit-identical to the
engine's reference class. Before starting anything, the compiled spec is
checked against the config: everything but the network must be the same.

    node paper/experiments/site/compile/build.mjs
    python paper/experiments/site/motor_imagery_experiments.py            # compile and check only
    python paper/experiments/site/motor_imagery_experiments.py --start    # and start the runs
    python paper/experiments/site/motor_imagery_experiments.py --only eeg_simpleconv --config config_online
    python paper/experiments/site/motor_imagery_experiments.py --only eegnet --block 0 --start   # a repetition (variants.py)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import yaml

from motor_imagery.variants import repetition
from runs import (Json, check_against_config, compile_graphs, ensure_fragment, ensure_preprocessing, network_experiment_graph,
                  pipeline_stages, start_runs)

MOTOR_IMAGERY: Path = Path(__file__).parent.parent / 'motor_imagery'


@dataclass(frozen=True)
class CanvasSpec:
    """A canvas model saved from its raw spec (as pasting it in the Model Editor's YAML panel would),
    with the editor's preview specs."""
    name: str
    path: Path
    context: Json


# model folder -> (its canvas model: a saved one's id or a CanvasSpec, run name, pipeline name)
CANVAS_MODELS: Dict[str, Tuple[Union[int, CanvasSpec], str, str]] = {
    'shallowconvnet': (17, 'ShallowConvNet - Schirrmeister 2017 (BCI IV 2a, T->E)', 'braindecode: causal 0-38 Hz, moving standardisation'),
    'eegnet':         (19, 'EEGNet - Lawhern 2018 (BCI IV 2a, T->E)', 'braindecode at 128 Hz: causal 4-40 Hz, moving standardisation'),
    'sccnet':         (15, 'SCCNet - Wei 2019 (BCI IV 2a, T->E)', 'SCCNet: 125 Hz, causal 0.5-38 Hz (microvolts)'),
    'eeg_simpleconv': (16, 'EEG-SimpleConv - El Ouahidi 2024 (BCI IV 2a, T->E)', 'EEG-SimpleConv: high-pass 0.5 Hz, Euclidean alignment, channel standardisation'),
    'ifnet':          (CanvasSpec('IFNet (filter bank input)', MOTOR_IMAGERY / 'ifnet' / 'canvas' / 'ifnet_fragment.yaml',
                                  {'n_channels': 44, 'n_times': 750, 'n_classes': 4, 'sfreq': 250.0}),
                       'IFNet - Wang 2023 (BCI IV 2a, T->E)', 'IFNet: microvolts, 4-16 and 16-40 Hz filter bank, 3 s crops'),
}
# A variant config's run and pipeline names add its label.
VARIANTS: Dict[str, str] = {'config_online': 'online'}


def experiment_graph(folder: str, variant: str, config: Json, repetition_label: str = '') -> Json:
    fragment, name, pipeline_name = CANVAS_MODELS[folder]
    fragment_id: int = fragment if isinstance(fragment, int) else ensure_fragment(fragment.name, fragment.path, fragment.context)
    label: str = VARIANTS.get(variant, '')
    if label:
        name, pipeline_name = f'{name}, {label}', f'{pipeline_name}, {label}'
    if repetition_label:   # the same pipeline: a repetition changes the seed or the validation only
        name = f'{name}, {repetition_label}'
    pipeline: Json = ensure_preprocessing(pipeline_name, pipeline_stages(config['preprocessing']))
    model: Json = {'type': 'groupRef', 'blockType': name.split(' - ')[0], 'params': {'savedModelId': fragment_id}}
    graph: Json = network_experiment_graph(fragment_id, name, config, model, pipeline)
    return {**graph, 'folder': folder, 'variant': variant, 'pipeline': pipeline}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--only', nargs='+', choices=list(CANVAS_MODELS), default=list(CANVAS_MODELS))
    parser.add_argument('--config', default='config', help="the folders' config to build, e.g. config_online")
    parser.add_argument('--seed', type=int, help="the run's global seed (a repetition, see variants.py)")
    parser.add_argument('--block', type=int, help='the validation block of the training session (BlockHoldout)')
    args = parser.parse_args()

    configs: Dict[str, Json] = {}
    repetition_suffix = repetition_label = ''
    for folder in args.only:
        loaded: Json = yaml.safe_load((MOTOR_IMAGERY / folder / f'{args.config}.yaml').read_text())
        configs[folder], repetition_suffix, repetition_label = repetition(loaded, args.seed, args.block)
    graphs: List[Json] = [experiment_graph(folder, args.config, config, repetition_label) for folder, config in configs.items()]
    compiled: Dict[str, Json] = compile_graphs(graphs, [graph['id'] for graph in graphs], [graph['pipeline'] for graph in graphs])
    suffix: str = ('' if args.config == 'config' else f'_{VARIANTS[args.config]}') + repetition_suffix
    for graph in graphs:
        result: Json = compiled[str(graph['id'])]
        check_against_config(result['config'], configs[graph['folder']])
        out: Path = MOTOR_IMAGERY / graph['folder'] / 'results' / f'site_spec{suffix}.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result['config'], indent=1))
        print(f"{graph['name']}: compiled, matches {args.config}.yaml -> {out}")
    if not args.start:
        return
    for graph_id, run in start_runs(graphs, compiled).items():
        folder: str = next(graph['folder'] for graph in graphs if str(graph['id']) == graph_id)
        (MOTOR_IMAGERY / folder / 'results' / f'site_run{suffix}.json').write_text(json.dumps(run, indent=1))


if __name__ == '__main__':
    main()
