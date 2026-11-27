"""
BruteExtraTree (Radwan et al. 2025), as in the authors' released notebook
(github.com/yradwan147/InnerSpeechMLPipeline, eeg-inner-speech-classification-
pipeline.ipynb): single extremely randomised trees that differ only in their random
seed, on the raw EEG of the action interval flattened to one vector per trial.

  data      : inner-speech trials (all of them: the notebook keeps the EMG-flagged
              ones), Nieto's select_time_window(t_start=1.5, t_end=3.5) at 256 Hz,
              i.e. 1.0-3.0 s after the cue (the epochs start 0.5 s before it);
  split     : per subject, stratified 70/30 (train_test_split, random_state=42; the
              notebook's subject-dependent line, now commented out in favour of a
              subject-independent GroupShuffleSplit);
  pipeline  : StandardScaler fitted on the training trials, then ExtraTreeClassifier;
  search    : 2,500 seeds.

SEED is the notebook's split, fixed in every run. The leak-free dev split is ours, not the
notebook's: leak_free.py and seed_spread.py draw it with their --seed (default 42, SEED's value).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import ExtraTreeClassifier

from inner_speech.trials import subject_trials

SUBJECTS: Tuple[int, ...] = tuple(range(1, 11))
SEED: int = 42
N_SEEDS: int = 2500
TMIN, TMAX = 1.0, 3.0
TEST_SIZE: float = 0.3
DEV_SIZE: float = 0.25

Split = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def subject_split(subject: int) -> Split:
    """(X_train, X_test, y_train, y_test) of one subject."""
    X, y, _ = subject_trials(subject, TMIN, TMAX, condition=1, remove_emg_trials=False)
    X = X.astype('float32').reshape(len(X), -1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)
    return X_train, X_test, y_train, y_test


def tree(seed: int) -> Pipeline:
    return Pipeline([('scaler', StandardScaler()), ('classifier', ExtraTreeClassifier(random_state=seed))])


def best_seed(X_fit: np.ndarray, y_fit: np.ndarray, X_score: np.ndarray, y_score: np.ndarray,
              seeds: range = range(N_SEEDS)) -> Tuple[int, float]:
    """The seed whose tree, fitted on X_fit, is most accurate on X_score (first one on ties)."""
    scaler = StandardScaler().fit(X_fit)
    X_fit_s, X_score_s = scaler.transform(X_fit), scaler.transform(X_score)
    best, best_accuracy = -1, -1.0
    for seed in seeds:
        accuracy = accuracy_score(y_score, ExtraTreeClassifier(random_state=seed).fit(X_fit_s, y_fit).predict(X_score_s))
        if accuracy > best_accuracy:
            best, best_accuracy = seed, accuracy
    return best, best_accuracy
