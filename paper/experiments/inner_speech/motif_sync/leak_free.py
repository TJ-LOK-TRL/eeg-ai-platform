"""
Motif Synchronization (Abreu, Vazquez & Castellano 2026) without the leak, in the
protocol of the site's experiment: outer stratified 5-fold CV (seed 42) per subject;
on each outer training split, a grid search over K (inner stratified 5-fold, seed 42)
in which standardisation, the single-feature ranking and the SVM are all refitted
inside every inner fold; the chosen K is refitted on the outer training split and
scored once on its test split. By default in the paper's setting, as the site's
experiment: every trial (EMG-flagged ones kept) and no standardisation, so that only the
selection differs from leaky.py --all-trials. --remove-emg and --scale give the
earlier variants (results/before_paper_setting/). K takes every value from 1 to 2816, as
leaky.py --every-k (Table 2's leaky row); --k-grid searches only the 17 values of K_SWEEP instead
(results/before_every_k/). --seed draws other outer and inner folds (default 42; another
seed writes its own file, e.g. leak_free_seed43.json).

    python paper/experiments/inner_speech/motif_sync/leak_free.py [--scale] [--remove-emg] [--k-grid] [--seed N]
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
from protocols import K_SWEEP, N_FEATURES, SEED, folds, nested_fold
from provenance import engine_commit


def run_fold(subject: int, fold: int, scale: bool, all_trials: bool, ks: Optional[List[int]],
             seed: int) -> Tuple[int, int, float, int, float, int]:
    X, y = subject_features(subject, remove_emg_trials=not all_trials)
    train, test = list(folds(seed).split(X, y))[fold]
    accuracy, k, inner = nested_fold(X, y, train, test, scale, ks, seed)
    return subject, fold, accuracy, k, inner, len(test)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--scale', action='store_true', help='standardise the features (the paper does not)')
    parser.add_argument('--remove-emg', action='store_true', help='remove the EMG-flagged trials (the paper keeps them)')
    parser.add_argument('--k-grid', action='store_true', help='only the 17 values of K_SWEEP (default: every K from 1 to 2816, as leaky.py --every-k)')
    parser.add_argument('--jobs', type=int, default=25)
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the outer and inner folds (default 42)')
    args = parser.parse_args()
    scale: bool = args.scale
    all_trials: bool = not args.remove_emg
    ks: Optional[List[int]] = None if args.k_grid else list(range(1, N_FEATURES + 1))
    out: Path = Path(__file__).parent / 'results' / ('leak_free' + ('_scaled' if scale else '') + ('_emg_removed' if args.remove_emg else '')
                                                     + ('_k_grid' if args.k_grid else '')
                                                     + ('' if args.seed == SEED else f'_seed{args.seed}') + '.json')

    started: float = time.perf_counter()
    for subject in SUBJECTS:
        subject_features(subject, remove_emg_trials=args.remove_emg)
    jobs = [(s, f) for s in SUBJECTS for f in range(5)]
    rows: List[Tuple[int, int, float, int, float, int]] = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_fold)(s, f, scale, all_trials, ks, args.seed) for s, f in jobs
    )
    per_subject: Dict[str, Dict[str, object]] = {}
    for subject in SUBJECTS:
        mine = sorted((r for r in rows if r[0] == subject), key=lambda r: r[1])
        # Mean over the outer folds, as the engine's evaluators (and so the site) report it.
        per_subject[str(subject)] = {
            'accuracy': float(np.mean([acc for _, _, acc, _, _, _ in mine])),
            'fold_accuracies': [acc for _, _, acc, _, _, _ in mine],
            'fold_k': [k for _, _, _, k, _, _ in mine],
            'fold_inner_scores': [inner for _, _, _, _, inner, _ in mine],
        }
    accuracies: np.ndarray = np.array([float(row['accuracy']) for row in per_subject.values()])
    summary = {'mean': float(accuracies.mean()), 'std': float(accuracies.std()), 'scaling': scale, 'k_sweep': K_SWEEP if ks is None else 'every K from 1 to 2816',
               'seed': args.seed, 'emg_trials_removed': args.remove_emg, 'seconds': time.perf_counter() - started}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary, 'per_subject': per_subject}, indent=2))
    for subject, row in per_subject.items():
        print(f"S{int(subject):02d}: {row['accuracy']:.4f}  K={row['fold_k']}")
    print(f"mean {summary['mean']:.4f} +- {summary['std']:.4f}  [{summary['seconds']:.0f}s] -> {out}")


if __name__ == '__main__':
    main()
