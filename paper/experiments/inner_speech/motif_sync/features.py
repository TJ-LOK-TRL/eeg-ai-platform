"""
Motif Synchronization features of Abreu, Vazquez & Castellano (2026), per subject:
InnerSpeech(condition=1), trials 1.0-3.0 s after the cue (inner_speech.trials) ->
MotifSynchronizationEncoder(max_123),
2816 graph features per trial (strength and PageRank, 11 bands). The encoder works
trial by trial and has no fitted state, so the features can be extracted once.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from inner_speech.trials import subject_trials
from src.models.encoders import MotifSynchronizationEncoder, MotifSynchronizationHParams

SUBJECTS: Tuple[int, ...] = tuple(range(1, 11))
CACHE_DIR: Path = Path(__file__).parent / '.cache'


def subject_features(subject: int, remove_emg_trials: bool, cache_dir: Path = CACHE_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """remove_emg_trials: drop the trials the dataset flags for EMG contamination (it keeps them and leaves the choice to its users)."""
    suffix: str = 'no_emg' if remove_emg_trials else 'all_trials'
    path: Path = cache_dir / f'sub-{subject:02d}_max_123_{suffix}.npz'
    if path.exists():
        cached = np.load(path)
        return cached['X'], cached['y']
    X_raw, y, specs = subject_trials(subject, 1.0, 3.0, condition=1, remove_emg_trials=remove_emg_trials)
    encoder = MotifSynchronizationEncoder(specs, MotifSynchronizationHParams(lag_strategy='max_123'))
    encoder.fit(X_raw, y)
    X: np.ndarray = encoder.extract_features(X_raw)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, y=y)
    return X, y
