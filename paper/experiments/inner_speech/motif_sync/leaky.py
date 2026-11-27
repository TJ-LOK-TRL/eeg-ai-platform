"""
Motif Synchronization (Abreu, Vazquez & Castellano 2026, reported 43.7%) with the
paper's own protocol: features ranked on all of a subject's trials, then the best
mean 5-fold CV accuracy over K reported. The ranking and the choice of K both see
the trials they are scored on.

By default EMG-flagged trials are removed and K takes the 17 values of K_SWEEP.
The paper keeps every trial (its per-subject accuracies are fractions of the full
trial counts, e.g. S6: 42.6% = 92/216) and adds the top-ranked features one at a
time, i.e. every K from 1 to 2816: --all-trials --every-k. --seed draws other folds
(default 42; another seed writes its own file, e.g. leaky_all_trials_every_k_seed43.json).

    python paper/experiments/inner_speech/motif_sync/leaky.py [--all-trials] [--every-k] [--seed N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed

from features import SUBJECTS, subject_features
from protocols import K_SWEEP, N_FEATURES, SEED, published_protocol
from provenance import engine_commit



def run_subject(subject: int, all_trials: bool, ks: Optional[List[int]], seed: int) -> Tuple[int, int, float, int]:
    X, y = subject_features(subject, remove_emg_trials=not all_trials)
    accuracy, k = published_protocol(X, y, ks, seed)
    return subject, len(y), accuracy, k


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-trials', action='store_true', help='keep the EMG-flagged trials, as the paper')
    parser.add_argument('--every-k', action='store_true', help='every K from 1 to 2816, as the paper')
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the folds (default 42)')
    args = parser.parse_args()
    ks: Optional[List[int]] = list(range(1, N_FEATURES + 1)) if args.every_k else None
    out: Path = Path(__file__).parent / 'results' / ('leaky' + ('_all_trials' if args.all_trials else '') + ('_every_k' if args.every_k else '')
                                                     + ('' if args.seed == SEED else f'_seed{args.seed}') + '.json')
    started: float = time.perf_counter()
    rows: List[Tuple[int, int, float, int]] = Parallel(n_jobs=len(SUBJECTS))(delayed(run_subject)(s, args.all_trials, ks, args.seed) for s in SUBJECTS)
    per_subject: Dict[str, Dict[str, float]] = {str(s): {'n_trials': n, 'accuracy': acc, 'best_k': k} for s, n, acc, k in rows}
    accuracies: np.ndarray = np.array([acc for _, _, acc, _ in rows])
    summary = {'mean': float(accuracies.mean()), 'std': float(accuracies.std()), 'k': 'every' if args.every_k else K_SWEEP, 'seed': args.seed,
               'emg_trials_removed': not args.all_trials, 'seconds': time.perf_counter() - started}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary, 'per_subject': per_subject}, indent=2))
    for s, n, acc, k in rows:
        print(f'S{s:02d}: {acc:.4f}  K={k}  n={n}')
    print(f"mean {summary['mean']:.4f} +- {summary['std']:.4f}  [{summary['seconds']:.0f}s] -> {out}")


if __name__ == '__main__':
    main()
