"""
Label-permutation test of the evaluation protocol of Abreu, Vazquez & Castellano
(2026), "Decoding inner speech with functional connectivity" (Thinking Out Loud,
inner speech, 4 classes, reported 43.7%).

The paper ranks the features on all of a subject's trials, then reports the
best mean 5-fold CV accuracy over the number of top-ranked features K - the
ranking and the choice of K both see the trials they are scored on. This
script runs that protocol on the engine's Motif Synchronization features with
the true labels, then N times with the labels shuffled within each session of
the subject. Shuffled labels carry no information, so whatever the protocol
scores on them is produced by the protocol itself. If the true-label score sits
inside that null distribution, the reported accuracy is not evidence of
decodable signal. Each session holds the same number of trials of each class
and the features tell the sessions apart, so labels are shuffled within a
session: shuffled across sessions, their classes would differ in session
make-up, which the true labels' do not.

Features: InnerSpeech(condition=1), trials 1.0-3.0 s after the cue as the site reads
them (inner_speech.trials), all trials - the paper kept the EMG-flagged ones - -> MotifSynchronizationEncoder(lag_strategy=max_123),
cached per subject (features.py). The protocol is leaky.py's (protocols.py):
ranking by single-feature RBF SVM accuracy (stratified 5-fold), RBF SVC, C=1,
gamma='scale', no scaling (as in the paper), every K from 1 to 2816 (as leaky.py --every-k, Table 2's leaky row);
--k-grid uses only the 17 values of K_SWEEP (results/before_every_k/).

Run from the site's root:

    source paper/experiments/env.sh
    CUDA_VISIBLE_DEVICES= python paper/experiments/inner_speech/motif_sync/permutation.py --permutations 100 [--k-grid]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from joblib import Parallel, delayed

from features import CACHE_DIR, SUBJECTS, subject_features
from inner_speech.trials import subject_trial_set
from protocols import K_SWEEP, N_FEATURES, SEED, published_protocol
from provenance import engine_commit

PAPER_ACCURACY: float = 0.437


def subject_data(subject: int, cache_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(features, labels, sessions) of all the subject's trials."""
    X, y = subject_features(subject, remove_emg_trials=False, cache_dir=cache_dir)
    trials, _ = subject_trial_set(subject, 1.0, 3.0, condition=1, remove_emg_trials=False)
    if not np.array_equal(trials.y, y):
        raise ValueError(f'S{subject:02d}: the cached features are not of the trials read now.')
    return X, y, trials.sessions


def shuffled_within_sessions(y: np.ndarray, sessions: np.ndarray, seed: int) -> np.ndarray:
    rng: np.random.Generator = np.random.default_rng(seed)
    labels: np.ndarray = y.copy()
    for session in np.unique(sessions):
        idx: np.ndarray = np.flatnonzero(sessions == session)
        labels[idx] = y[rng.permutation(idx)]
    return labels


def run_one(subject: int, permutation: int, ks: Optional[List[int]], X: np.ndarray, y: np.ndarray, sessions: np.ndarray) -> Tuple[int, int, float, int]:
    """permutation 0 is the true labels; the others shuffle them within each session, with their own seed."""
    labels: np.ndarray = y if permutation == 0 else shuffled_within_sessions(y, sessions, permutation)
    score, k = published_protocol(X, labels, ks)
    return subject, permutation, score, k


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--permutations', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=24)
    parser.add_argument('--k-grid', action='store_true', help='only the 17 values of K_SWEEP (default: every K from 1 to 2816, as leaky.py --every-k)')
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results' / 'permutation.json')
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    started: float = time.perf_counter()
    features: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {subject: subject_data(subject, args.cache_dir) for subject in SUBJECTS}
    print(f'features ready in {time.perf_counter() - started:.0f}s', flush=True)

    jobs = [(subject, permutation) for permutation in range(args.permutations + 1) for subject in SUBJECTS]
    ks: Optional[List[int]] = None if args.k_grid else list(range(1, N_FEATURES + 1))
    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_one)(s, p, ks, *features[s]) for s, p in jobs)

    score: Dict[Tuple[int, int], float] = {(s, p): acc for s, p, acc, _ in results}
    best_k: Dict[Tuple[int, int], int] = {(s, p): k for s, p, _, k in results}
    perms: range = range(1, args.permutations + 1)
    per_subject: Dict[str, Dict[str, object]] = {}
    for subject in SUBJECTS:
        true_score: float = score[(subject, 0)]
        null: np.ndarray = np.array([score[(subject, p)] for p in perms])
        per_subject[str(subject)] = {
            'n_trials': int(len(features[subject][1])),
            'true_labels': true_score,
            'true_labels_best_k': best_k[(subject, 0)],
            'null_mean': float(null.mean()),
            'null_95th_percentile': float(np.percentile(null, 95)),
            'p_value': float((1 + np.sum(null >= true_score)) / (1 + len(null))),
        }
    true_mean: float = float(np.mean([score[(s, 0)] for s in SUBJECTS]))
    null_means: np.ndarray = np.array([np.mean([score[(s, p)] for s in SUBJECTS]) for p in perms])
    summary: Dict[str, object] = {
        'paper_reported': PAPER_ACCURACY,
        'true_labels_mean': true_mean,
        'null_mean_of_means': float(null_means.mean()),
        'null_95th_percentile_of_means': float(np.percentile(null_means, 95)),
        'null_max_of_means': float(null_means.max()),
        'p_value_mean': float((1 + np.sum(null_means >= true_mean)) / (1 + len(null_means))),
        'permutations': args.permutations,
        'shuffle': 'within each session',
        'k_sweep': K_SWEEP if ks is None else 'every K from 1 to 2816',
        'seed': SEED,
        'seconds': time.perf_counter() - started,
    }
    args.out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary, 'per_subject': per_subject}, indent=2))

    print(f"\nPaper's protocol, mean over {len(SUBJECTS)} subjects")
    print(f'  true labels:      {true_mean:.4f}   (paper reports {PAPER_ACCURACY})')
    print(f'  shuffled labels:  mean {null_means.mean():.4f}, 95th percentile {np.percentile(null_means, 95):.4f}, '
          f'max {null_means.max():.4f}  ({args.permutations} permutations)')
    print(f"  p (true >= shuffled): {summary['p_value_mean']:.3f}")
    for subject, row in per_subject.items():
        print(f"  S{int(subject):02d}: true {row['true_labels']:.3f}  null mean {row['null_mean']:.3f}  "
              f"95th {row['null_95th_percentile']:.3f}  p {row['p_value']:.3f}")
    print(f"total {summary['seconds']:.0f}s -> {args.out}")


if __name__ == '__main__':
    main()
