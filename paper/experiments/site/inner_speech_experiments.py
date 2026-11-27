"""
The leak-free inner-speech experiments of paper/experiments/inner_speech, built as
site experiments (canvas graphs compiled by the site's frontend code and started on
its run queue; see runs.py). Each compiled spec is saved next to the study's
results, and the started run's ids with it.

    node paper/experiments/site/compile/build.mjs
    python paper/experiments/site/inner_speech_experiments.py <study>            # compile only
    python paper/experiments/site/inner_speech_experiments.py <study> --start    # and start the runs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from itertools import product
from typing import Callable, Dict, List, Tuple

from inner_speech.trials import epoching
from runs import Json, compile_graphs, edges, ensure_fragment, ensure_preprocessing, preprocessing_node, ref_node, start_node, start_runs

INNER_SPEECH: Path = Path(__file__).parent.parent / 'inner_speech'
Study = Dict[str, list]
SUBJECTS: List[int] = list(range(1, 11))


def motif_sync_graphs() -> List[Json]:
    """
    Motif synchronisation (Abreu, Vazquez & Castellano 2026), nested, in the paper's
    setting: inner-speech trials 1.0-3.0 s after the cue, every trial (EMG-flagged ones
    kept), no standardisation; per subject a stratified 5-fold CV whose training folds fit
    the single-feature SVM ranking and the number K of top features (an inner stratified
    5-fold over every K from 1 to 2816, as the paper's protocol); RBF SVM, C=1, gamma='scale', on the unscaled features
    (SVMClassifier standardises by default, so scale is set to False). As
    motif_sync/leak_free.py with its defaults.
    """
    nodes: List[Json] = [
        start_node(),
        ref_node('dataset', 'dataset', {'InnerSpeech': {'subjects': SUBJECTS, 'condition': 1, 'remove_emg_trials': False}}, -160, 0),
        ref_node('epoching', 'epoching', epoching(1.0, 3.0), -160, 120),
        ref_node('evaluator', 'evaluator', {'IntraSubjectKFoldEvaluator': {'n_splits': 5, 'validation_ratio': 0}}, -160, 240),
        ref_node('encoder', 'encoder', {'MotifSynchronizationEncoder': {'lag_strategy': 'max_123'}}, 0, 0, hparams='MotifSynchronizationHParams'),
        ref_node('step', 'selector', {'KBestSelector': {'score_func': 'single_feature_svm'}}, 400, 0,
                 grid={'k': list(range(1, 2817))}),
        ref_node('classifier', 'classifier', {'SVMClassifier': {'kernel': 'rbf', 'C': 1, 'gamma': 'scale', 'scale': False}}, 600, 0,
                 pipeline={'cv': {'StratifiedFolds': {'n_splits': 5, 'shuffle': True, 'seed': 42}}}),
    ]
    return [{'id': 100, 'name': 'Motif Sync - Abreu 2026 (leak-free, nested)', 'study': 'motif_sync', 'key': 'all', 'nodes': nodes,
             'edges': edges([('start', 'dataset'), ('start', 'epoching'), ('start', 'evaluator'), ('start', 'encoder'),
                             ('encoder', 'selector'), ('selector', 'classifier')])}]


def itc_graphs() -> List[Json]:
    """
    ITC (Lopez-Bernal et al. 2024), one experiment per session: the action interval
    0.5-3.0 s after the cue (ITCEncoder drops its first 0.5 s and times its features
    from 0.5 s), the paper's stratified 5-fold CV per subject (seed 42), references from
    each fold's training trials only (ITCEncoder.fit), the paper's relative phase error
    (its eq. (2)), RBF SVM on the unscaled features.
    """
    graphs: List[Json] = []
    for session in (1, 2, 3):
        nodes: List[Json] = [
            start_node(),
            ref_node('dataset', 'dataset', {'InnerSpeech': {'subjects': SUBJECTS, 'condition': 1, 'sessions': [session]}}, -160, 0),
            ref_node('epoching', 'epoching', epoching(0.5, 3.0), -160, 120),
            ref_node('evaluator', 'evaluator', {'IntraSubjectKFoldEvaluator': {'n_splits': 5, 'validation_ratio': 0}}, -160, 240),
            ref_node('encoder', 'encoder', {'ITCEncoder': {'time_origin': 0.5, 'phase_error': 'relative'}}, 0, 0, hparams='ITCHParams'),
            ref_node('classifier', 'classifier', {'SVMClassifier': {'scale': False}}, 260, 0),
        ]
        graphs.append({'id': 100 + session, 'name': f'ITC - Lopez-Bernal 2024 (leak-free, paper window, 5-fold, relative error), session {session}',
                       'study': 'itc', 'key': f'session_{session}', 'nodes': nodes,
                       'edges': edges([('start', 'dataset'), ('start', 'epoching'), ('start', 'evaluator'), ('start', 'encoder'),
                                       ('encoder', 'classifier')])})
    return graphs


def bruteextratree_graphs() -> List[Json]:
    """
    BruteExtraTree (Radwan et al. 2025) as in the authors' notebook: inner-speech trials
    1.0-3.0 s after the cue, EMG-flagged ones kept, a stratified 70/30 split per
    subject; standardisation, then 2,500 seeds of ExtraTreeClassifier searched on a
    stratified 25% dev split of the training trials, the chosen tree kept as fitted. As the
    notebook, two searches (seeds 0-2499, then 2500-4999), one run each; the paper reports
    their mean (bruteextratree/leak_free.py does both).
    """
    return [_bruteextratree_graph(search) for search in (1, 2)]


def _bruteextratree_graph(search: int) -> Json:
    seeds: List[int] = [(search - 1) * 2500, search * 2500]
    nodes: List[Json] = [
        start_node(),
        ref_node('dataset', 'dataset', {'InnerSpeech': {'subjects': SUBJECTS, 'condition': 1, 'remove_emg_trials': False}}, -160, 0),
        ref_node('epoching', 'epoching', epoching(1.0, 3.0), -160, 120),
        ref_node('evaluator', 'evaluator', {'IntraSubjectFixedEvaluator': {'test_ratio': 0.3, 'validation_ratio': 0}}, -160, 240),
        ref_node('encoder', 'encoder', {'IdentityEncoder': {}}, 0, 0, hparams='BaseHParams'),
        ref_node('step', 'scaling', {'StandardScaling': {}}, 200, 0),
        ref_node('classifier', 'classifier', {'ExtraTreeClassifier': {}}, 400, 0,
                 grid={'random_state': {'range': seeds}},
                 pipeline={'cv': {'StratifiedHoldout': {'test_size': 0.25, 'seed': 42}}, 'refit': False}),
    ]
    return {'id': 109 + search, 'name': f'BruteExtraTree - Radwan 2025 (leak-free, notebook setup), search {search}',
            'study': 'bruteextratree', 'key': 'all' if search == 1 else f'search_{search}',
            'nodes': nodes, 'edges': edges([('start', 'dataset'), ('start', 'epoching'), ('start', 'evaluator'), ('start', 'encoder'),
                                            ('encoder', 'scaling'), ('scaling', 'classifier')])}


BILSTM_CANVAS: Path = INNER_SPEECH / 'bilstm' / 'canvas'
BILSTM_PIPELINE: Tuple[str, Dict[str, List[Json]]] = (
    'Per-trial z-score, clipped to 5', {'split': [{'ZScoreNormalizer': {}}, {'ClipNormalizer': {'min': -5.0, 'max': 5.0}}]})


def bilstm_graphs() -> Study:
    """
    BiLSTM (Gasparini et al. 2022), inner speech only, one experiment per size of the grid:
    the action interval 0.5-3.0 s, every trial kept, per-trial z-score clipped to 5,
    subject-dependent stratified 4-fold CV (seed 42) with 10% of the training folds for
    early stopping (patience 50, best validation loss kept); SGD lr 0.01, momentum 0.9,
    weight decay 1e-4, batch 64, up to 400 epochs. The network is the canvas BiLSTM of
    that size (bilstm/canvas, the engine's BiLSTMGaspariniModel block by block).
    """
    pipeline: Json = ensure_preprocessing(*BILSTM_PIPELINE)
    context: Json = {'n_channels': 128, 'n_times': 640, 'n_classes': 4, 'sfreq': 256.0}
    trainer: Json = {'TrainerConfig': {'n_epochs': 400, 'batch_size': 64, 'lr': 0.01, 'optimizer': 'sgd',
                                       'optimizer_kwargs': {'momentum': 0.9}, 'weight_decay': 0.0001,
                                       'callbacks': [{'EarlyStoppingCallback': {'patience': 50}}]}}
    graphs: List[Json] = []
    fragment_ids: List[int] = []
    for h, n, d in product((64, 128), (1, 2), (32, 64)):
        key = f'h{h}_l{n}_d{d}'
        fragment_id = ensure_fragment(f'BiLSTM ({key})', BILSTM_CANVAS / f'bilstm_{key}.yaml', context)
        fragment_ids.append(fragment_id)
        nodes: List[Json] = [
            start_node(),
            ref_node('dataset', 'dataset', {'InnerSpeech': {'subjects': SUBJECTS, 'condition': 1, 'remove_emg_trials': False}}, -180, 0),
            ref_node('epoching', 'epoching', epoching(0.5, 3.0), -180, 120),
            preprocessing_node(pipeline, -180, 240),
            {'id': 'model', 'type': 'groupRef', 'position': {'x': 180, 'y': 0}, 'blockType': f'BiLSTM ({key})', 'params': {'savedModelId': fragment_id}},
            ref_node('trainer', 'trainer', trainer, 360, 0),
            ref_node('evaluator', 'evaluator', {'IntraSubjectKFoldEvaluator': {'n_splits': 4, 'validation_ratio': 0.1}}, 540, 0),
        ]
        chain = ['start', 'dataset', 'model', 'trainer', 'evaluator']
        graphs.append({'id': 120 + len(graphs), 'name': f'BiLSTM - Gasparini 2022 (leak-free, {key})', 'study': 'bilstm', 'key': key,
                       'nodes': nodes, 'edges': edges(list(zip(chain, chain[1:])) + [('start', 'epoching'), ('start', 'preprocessing')])})
    return {'graphs': graphs, 'fragments': fragment_ids, 'pipelines': [pipeline]}


NETTRAST_CANVAS: Path = INNER_SPEECH / 'nettrast' / 'canvas' / 'nettrast_notebook.yaml'
NETTRAST_PIPELINE: Tuple[str, Dict[str, List[Json]]] = (
    'NetTraST: microvolts, 1 s crops', {'recordings': [{'ToMicrovolts': {}}], 'split': [{'RandomCropAugmentation': {'window_size': 1024}}]})


def nettrast_graphs() -> Study:
    """
    NetTraST (Gallo & Corchs 2024), leak-free, the notebook's network (nettrast/canvas, verified
    against nettrast/notebook_model.py): inner-speech trials of the unfiltered 1024 Hz epochs,
    every trial kept, in microvolts (the notebook scales volts by 1000; its first BatchNorm
    normalises each time position), 1.0-3.0 s after the cue. Each training batch is cropped to
    1 s starting anywhere in [1.0, 2.0] s, validation and test to 2.0-3.0 s (the notebook's
    [1.5, 2.5] and [2.5, 3.5) s of its epochs, which start at -0.5 s). Per subject 20% of the
    trials test, 20% of the rest validation, both unstratified with random_state 1, the evaluator's
    one random_state for both splits (the notebook's train_test_split; leak_free.py draws its
    validation split with its --seed, so the site's is leak_free.py --seed 1's); Adam 1e-3, batch
    128, up to 1000 epochs, the epoch of best validation accuracy kept and training stopped 300
    epochs after it (as leak_free.py).
    """
    pipeline: Json = ensure_preprocessing(*NETTRAST_PIPELINE)
    context: Json = {'n_channels': 128, 'n_times': 1024, 'n_classes': 4, 'sfreq': 1024.0}
    fragment_id: int = ensure_fragment('NetTraST (notebook)', NETTRAST_CANVAS, context)
    trainer: Json = {'TrainerConfig': {
        'n_epochs': 1000, 'batch_size': 128, 'lr': 0.001, 'optimizer': 'adam',
        'callbacks': [
            {'AugmentationCallback': {'augmentations': [
                {'RandomCropAugmentation': {'window_size': 1024, 'train_starts': [0, 1024], 'eval_start': 1024}}]}},
            {'EarlyStoppingCallback': {'monitor': 'val_acc', 'mode': 'max', 'patience': 301, 'min_delta': 0.0}},
        ]}}
    nodes: List[Json] = [
        start_node(),
        ref_node('dataset', 'dataset', {'InnerSpeech': {'subjects': SUBJECTS, 'condition': 1, 'derivative': 'unfiltered_1024',
                                                        'remove_emg_trials': False}}, -180, 0),
        ref_node('epoching', 'epoching', epoching(1.0, 3.0), -180, 120),
        preprocessing_node(pipeline, -180, 240),
        {'id': 'model', 'type': 'groupRef', 'position': {'x': 60, 'y': 0}, 'blockType': 'NetTraST (notebook)', 'params': {'savedModelId': fragment_id}},
        ref_node('trainer', 'trainer', trainer, 300, 0),
        ref_node('evaluator', 'evaluator', {'IntraSubjectFixedEvaluator': {
            'test_ratio': 0.2, 'validation_ratio': 0.2, 'random_state': 1, 'test_split': {'RandomHoldout': {'stratify': False}},
            'validation_split': {'RandomHoldout': {'stratify': False}}}}, 540, 0),
    ]
    chain: List[str] = ['start', 'dataset', 'model', 'trainer', 'evaluator']
    graph: Json = {'id': 130, 'name': 'NetTraST - Gallo 2024 (leak-free, notebook network)', 'study': 'nettrast', 'key': 'notebook',
                   'nodes': nodes, 'edges': edges(list(zip(chain, chain[1:])) + [('start', 'epoching'), ('start', 'preprocessing')])}
    return {'graphs': [graph], 'fragments': [fragment_id], 'pipelines': [pipeline]}


def plain(graphs: Callable[[], List[Json]]) -> Callable[[], Study]:
    return lambda: {'graphs': graphs(), 'fragments': [], 'pipelines': []}


STUDIES: Dict[str, Callable[[], Study]] = {'motif_sync': plain(motif_sync_graphs), 'itc': plain(itc_graphs), 'bruteextratree': plain(bruteextratree_graphs), 'bilstm': bilstm_graphs, 'nettrast': nettrast_graphs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('study', choices=list(STUDIES))
    parser.add_argument('--start', action='store_true')
    args = parser.parse_args()

    study: Study = STUDIES[args.study]()
    graphs: List[Json] = study['graphs']
    compiled: Dict[str, Json] = compile_graphs(graphs, study['fragments'], study['pipelines'])
    out_dir: Path = INNER_SPEECH / args.study / 'results' / 'site'
    out_dir.mkdir(parents=True, exist_ok=True)
    for graph in graphs:
        (out_dir / f"{graph['key']}_spec.json").write_text(json.dumps(compiled[str(graph['id'])]['config'], indent=1))
        print(f"{graph['name']}: compiled")
    if not args.start:
        return
    for graph_id, run in start_runs(graphs, compiled).items():
        key: str = next(graph['key'] for graph in graphs if str(graph['id']) == graph_id)
        (out_dir / f'{key}_run.json').write_text(json.dumps(run, indent=1))


if __name__ == '__main__':
    main()
