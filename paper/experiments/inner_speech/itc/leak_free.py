"""
ITC (Lopez-Bernal et al. 2024) without the leak: per subject and session, one
stratified 70/30 split (seed 42); the references come from the training trials only,
and the test trials are classified once. The training trials are measured against
references they helped build, which test trials never are; with --cross-fit each
training trial is measured against references from the other training folds only
(features.cross_fitted_training_features).

With --folds, the paper's own stratified 5-fold CV (seed 42, the folds of leaky.py)
instead of the 70/30 split, the protocol of the site's ITC experiments: per fold, the
references from that fold's training trials only, and the session's accuracy the mean
over the folds. With --folds, --seed draws other folds (default 42; features.py --folds
--seed N first; another seed writes its own file, e.g. leak_free_kfold_relative_seed43.json).

    python paper/experiments/inner_speech/itc/leak_free.py [--folds [--seed N]] [--cross-fit] [--error relative]
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from features import (CROSS_FIT_FOLDS, N_FOLDS, PHASE_ERRORS, SEED, SESSIONS, SUBJECTS, cache_suffix,
                      cross_fitted_training_features, kfold_cross_fitted_training_features, kfold_session_features,
                      seed_suffix, session_features)
from provenance import engine_commit

RESULTS: Path = Path(__file__).parent / 'results'


def scores(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
    """(SVM, kNN) test accuracy."""
    svm: float = float(SVC(kernel='rbf', C=1.0, gamma='scale').fit(X_train, y_train).score(X_test, y_test))
    knn: float = float(KNeighborsClassifier(n_neighbors=9).fit(X_train, y_train).score(X_test, y_test))
    return svm, knn


def split_row(subject: int, session: int, cross_fit: bool, error: str, seed: int = SEED) -> Dict[str, Any]:
    features = session_features(subject, session, error)
    X, y, train, test = features['X_leak_free'], features['y'], features['train_idx'], features['test_idx']
    X_train: np.ndarray = cross_fitted_training_features(subject, session, error) if cross_fit else X[train]
    svm, knn = scores(X_train, y[train], X[test], y[test])
    return {'svm': svm, 'knn': knn, 'n_train': int(len(train)), 'n_test': int(len(test))}


def folds_row(subject: int, session: int, cross_fit: bool, error: str, seed: int = SEED) -> Dict[str, Any]:
    features = kfold_session_features(subject, session, error, seed)
    X, y, test_fold = features['X'], features['y'], features['test_fold']
    X_train: np.ndarray = kfold_cross_fitted_training_features(subject, session, error) if cross_fit else X
    per_fold: List[Tuple[float, float]] = [
        scores(X_train[k][test_fold != k], y[test_fold != k], X[k][test_fold == k], y[test_fold == k]) for k in range(N_FOLDS)]
    return {'svm': float(np.mean([svm for svm, _ in per_fold])), 'knn': float(np.mean([knn for _, knn in per_fold])),
            'svm_folds': [svm for svm, _ in per_fold], 'knn_folds': [knn for _, knn in per_fold], 'n_trials': int(len(y))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', action='store_true', help="the paper's 5-fold CV instead of the 70/30 split")
    parser.add_argument('--cross-fit', action='store_true', help='cross-fitted features for the training trials')
    parser.add_argument('--error', choices=PHASE_ERRORS, default='circular', help='phase error (default circular)')
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the 5-fold CV, --folds only (default 42)')
    args = parser.parse_args()
    if args.seed != SEED and (not args.folds or args.cross_fit):
        parser.error('--seed repeats the leak-free 5-fold protocol: it needs --folds, without --cross-fit')
    started: float = time.perf_counter()
    row = folds_row if args.folds else split_row
    rows: Dict[str, Dict[str, Any]] = {}
    for subject, session in product(SUBJECTS, SESSIONS):
        key: str = f'S{subject:02d}-ses{session}'
        rows[key] = row(subject, session, args.cross_fit, args.error, args.seed)
        print(f"{key}: SVM {rows[key]['svm']:.4f}  kNN {rows[key]['knn']:.4f}", flush=True)
    svm, knn = (np.array([row[name] for row in rows.values()]) for name in ('svm', 'knn'))
    summary = {'svm_mean': float(svm.mean()), 'svm_std': float(svm.std()), 'knn_mean': float(knn.mean()),
               'knn_std': float(knn.std()), 'split': f'{N_FOLDS}-fold CV' if args.folds else '70/30',
               'cross_fit_folds': CROSS_FIT_FOLDS if args.cross_fit else None, 'phase_error': args.error,
               'seconds': time.perf_counter() - started}
    name: str = f"leak_free{'_kfold' if args.folds else ''}{'_cross_fit' if args.cross_fit else ''}{cache_suffix(args.error)}{seed_suffix(args.seed)}"
    out: Path = RESULTS / f'{name}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary, 'per_session': rows}, indent=2))
    print(f"SVM {summary['svm_mean']:.4f} +- {summary['svm_std']:.4f}  kNN {summary['knn_mean']:.4f} +- {summary['knn_std']:.4f}")


if __name__ == '__main__':
    main()
