"""
The two evaluation protocols compared for Motif Synchronization, on precomputed
features. Neither uses the engine: ranking, search and scoring are plain sklearn.

Ranking: every feature on its own, the mean accuracy of an RBF SVM (C=1,
gamma='scale') over a shuffled stratified 5-fold CV (seed 42) of that column,
features ordered by descending score. Classifier: the same SVM on the top K.

The seed draws the trials of each fold (folds()), for the ranking and the protocols
alike. It is the protocols' only random draw: the SVM and the ranking are
deterministic given the folds. Default 42; the scripts' --seed repeats a protocol
with other draws.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_FEATURES: int = 2816   # 11 bands x 128 channels x 2 graph measures
K_SWEEP: List[int] = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2000, 2816]
SEED: int = 42
N_SPLITS: int = 5

# Rankings by (data, seed): the grid search refits the ranking for every K on the same
# training data, and the ranking does not depend on K.
_RANKINGS: Dict[str, np.ndarray] = {}


def svm() -> SVC:
    return SVC(kernel='rbf', C=1.0, gamma='scale')


def folds(seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)


def single_feature_ranking(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    key: str = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(y).tobytes() + str(seed).encode()).hexdigest()
    if key not in _RANKINGS:
        scores = np.array([cross_val_score(svm(), X[:, j:j + 1], y, cv=folds(seed)).mean() for j in range(X.shape[1])])
        _RANKINGS[key] = np.argsort(scores)[::-1]
    return _RANKINGS[key]


class TopKBySingleFeatureSVM(BaseEstimator, TransformerMixin):
    def __init__(self, k: int = 10, seed: int = SEED) -> None:
        self.k = k
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'TopKBySingleFeatureSVM':
        self.idx_: np.ndarray = single_feature_ranking(X, y, self.seed)[:self.k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.idx_]


def published_protocol(X: np.ndarray, y: np.ndarray, ks: Optional[List[int]] = None, seed: int = SEED) -> Tuple[float, int]:
    """The paper's: rank on all trials, report the best mean 5-fold CV accuracy over K (K_SWEEP unless given)."""
    ks = K_SWEEP if ks is None else ks
    order: np.ndarray = single_feature_ranking(X, y, seed)
    scores: List[float] = [float(cross_val_score(svm(), X[:, order[:k]], y, cv=folds(seed)).mean()) for k in ks]
    best: int = int(np.argmax(scores))
    return scores[best], ks[best]


def nested_fold(
    X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, scale: bool, ks: Optional[List[int]] = None,
    seed: int = SEED,
) -> Tuple[float, int, float]:
    """
    One outer fold of the leak-free protocol: on the training trials only, a grid
    search over K whose every candidate (scaling, ranking, SVM) is refitted inside
    each inner fold; the chosen K is refitted on all training trials and scored once
    on the test trials (K over K_SWEEP unless ks is given). Returns (test accuracy, chosen K, inner score).
    """
    steps: List[Tuple[str, Optional[BaseEstimator]]] = [('scale', StandardScaler())] if scale else []
    pipeline = Pipeline(steps + [('select', TopKBySingleFeatureSVM(seed=seed)), ('clf', svm())])
    search = GridSearchCV(pipeline, {'select__k': K_SWEEP if ks is None else ks}, cv=folds(seed), n_jobs=1, refit=True)
    search.fit(X[train], y[train])
    accuracy: float = float(search.score(X[test], y[test]))
    return accuracy, int(search.best_params_['select__k']), float(search.best_score_)
