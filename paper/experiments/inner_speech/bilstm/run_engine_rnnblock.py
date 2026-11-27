"""
SUPERSEDED by run.py: the engine's RNNBlock keeps the last time step of both directions,
so its backward half has seen one sample - this is effectively a forward-only LSTM.
Kept for the record (results/before_trials_loader/engine_rnnblock/).

BiLSTM (Gasparini, Cazzaniga & Saibene 2022, reported 36.1%). No code is public and
the architecture was tuned "by a trial and error process, focusing on the accuracy
and loss trend", with its sizes not reported. This runs the paper's protocol as far
as it is given - inner speech, the 2.5 s action interval (1.0-3.5 s), per-trial
z-score clipped to [-5, 5], subject-dependent 4-fold CV, categorical cross-entropy -
over a grid of 8 plausible sizes (hidden 64/128 x layers 1/2 x dense 32/64), each a
raw engine spec run once (seed 42). Training: SGD (lr 0.01, momentum 0.9, weight
decay 1e-4), batch 64, up to 400 epochs, early stopping on 10% of the training folds.

    python paper/experiments/inner_speech/bilstm/run_engine_rnnblock.py
"""
from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from joblib import Parallel, delayed

from src.experiments.yaml.loader import ExperimentYamlLoader
from provenance import engine_commit

OUT: Path = Path(__file__).parent / 'results' / 'engine_rnnblock' / 'grid.json'
SIZES: List[Dict[str, int]] = [{'hidden_size': h, 'num_layers': n, 'dense_size': d} for h, n, d in product((64, 128), (1, 2), (32, 64))]

Json = Dict[str, Any]


def spec(sizes: Dict[str, int]) -> Json:
    return {
        'dataset': {'InnerSpeech': {'subjects': list(range(1, 11)), 'condition': 1, 'tmin': 1.0, 'tmax': 3.5}},
        'preprocessing': {'split': [{'ZScoreNormalizer': {}}, {'ClipNormalizer': {'min': -5.0, 'max': 5.0}}]},
        'evaluation': {'IntraSubjectKFoldEvaluator': {'n_splits': 4, 'validation_ratio': 0.1}},
        'model': {'NNWrapper': {
            'nn_model': {'BiLSTMGaspariniModel': {'specs': '$specs', 'hparams': {'BiLSTMGaspariniHParams': sizes}}},
            'config': {'TrainerConfig': {
                'n_epochs': 400, 'batch_size': 64, 'lr': 0.01, 'optimizer': 'sgd', 'optimizer_kwargs': {'momentum': 0.9},
                'weight_decay': 0.0001, 'callbacks': [{'EarlyStoppingCallback': {'patience': 50}}],
            }},
        }},
    }


def run(sizes: Dict[str, int]) -> Json:
    started = time.perf_counter()
    result = ExperimentYamlLoader.load(spec(sizes)).run()[0]
    per_subject = {str(s): float(r.accuracy) for s, r in result.per_subject_results.items()}
    return {'sizes': sizes, 'mean': float(np.mean(list(per_subject.values()))), 'std': float(np.std(list(per_subject.values()))),
            'per_subject': per_subject, 'seconds': time.perf_counter() - started}


def main() -> None:
    rows: List[Json] = Parallel(n_jobs=4)(delayed(run)(sizes) for sizes in SIZES)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'engine_commit': engine_commit(), 'grid': rows, 'spec_example': spec(SIZES[0])}, indent=2))
    for row in sorted(rows, key=lambda r: -r['mean']):
        print(f"{row['sizes']}: {row['mean']:.4f} +- {row['std']:.4f}")


if __name__ == '__main__':
    main()
