"""
ITC (Lopez-Bernal et al. 2024, reported 59.6% SVM / 56.1% kNN) with the paper's
protocol: references from all of the session's trials, then stratified 5-fold CV
per subject and session (seed 42). The test trials of every fold helped choose the
references their features are measured against. --seed draws other folds (default 42;
another seed writes its own file, e.g. leaky_relative_seed43.json); the features do not
depend on it.

    python paper/experiments/inner_speech/itc/leaky.py [--error relative] [--seed N]
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from features import PHASE_ERRORS, SEED, SESSIONS, SUBJECTS, cache_suffix, seed_suffix, session_features
from provenance import engine_commit

RESULTS: Path = Path(__file__).parent / 'results'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--error', choices=PHASE_ERRORS, default='circular', help='phase error (default circular)')
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the folds (default 42)')
    args = parser.parse_args()
    started: float = time.perf_counter()
    rows: Dict[str, Dict[str, float]] = {}
    for subject, session in product(SUBJECTS, SESSIONS):
        features = session_features(subject, session, args.error)
        X, y = features['X_leaky'], features['y']
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        rows[f'S{subject:02d}-ses{session}'] = {
            'svm': float(cross_val_score(SVC(kernel='rbf', C=1.0, gamma='scale'), X, y, cv=cv).mean()),
            'knn': float(cross_val_score(KNeighborsClassifier(n_neighbors=9), X, y, cv=cv).mean()),
            'n_trials': int(len(y)),
        }
        print(f"S{subject:02d} ses{session}: SVM {rows[f'S{subject:02d}-ses{session}']['svm']:.4f}  "
              f"kNN {rows[f'S{subject:02d}-ses{session}']['knn']:.4f}  [{time.perf_counter() - started:.0f}s]", flush=True)
    svm, knn = (np.array([row[name] for row in rows.values()]) for name in ('svm', 'knn'))
    summary = {'svm_mean': float(svm.mean()), 'svm_std': float(svm.std()), 'knn_mean': float(knn.mean()),
               'knn_std': float(knn.std()), 'phase_error': args.error, 'seconds': time.perf_counter() - started}
    out: Path = RESULTS / f'leaky{cache_suffix(args.error)}{seed_suffix(args.seed)}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary, 'per_session': rows}, indent=2))
    print(f"SVM {summary['svm_mean']:.4f} +- {summary['svm_std']:.4f}  kNN {summary['knn_mean']:.4f} +- {summary['knn_std']:.4f}")


if __name__ == '__main__':
    main()
