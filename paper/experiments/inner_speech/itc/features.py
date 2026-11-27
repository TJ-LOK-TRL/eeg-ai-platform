"""
Inter-trial coherence features of Lopez-Bernal et al. (2024), per subject and session
(Thinking Out Loud, inner speech, action interval 0.5-3.0 s after the cue at 256 Hz):

1. Morlet transform: 300 log-spaced frequencies 0.5-100 Hz, n_cycles = f / 2, time
   kept from 1.0 s (the paper drops the first 0.5 s of the interval).
2. References, per word, from a set of reference trials: per channel, the 15
   (frequency, time) points of highest ITC over that word's reference trials and
   the circular mean phase there; 4 words x 15 = 60 references per channel.
3. Every trial, per channel: its phase error 1 - cos(phase - reference phase) at
   the 60 references; the 15 smallest give (frequency, time, error), 5760 features.
   With error='relative', the paper's eq. (2) instead, |(phase - ref) / ref|, which is
   not circular; its features are cached and reported apart (suffix _relative).

The paper takes the references from all of the session's trials (leaky); the
leak-free version takes them from the training trials only. Both are computed here
in one pass over the trials, from the same transform. A training trial measured
against references it helped build matches its own word better than any test trial
can; cross-fitting (cross_fitted_training_features) measures each training trial
against references from the other training trials only.

The leak-free version also runs in the paper's own stratified 5-fold CV (folds(): the
folds of leaky.py and of the site's IntraSubjectKFoldEvaluator): per fold, references
from that fold's training trials only, and every trial measured against them
(kfold_session_features; cross-fitted within each fold's training trials:
kfold_cross_fitted_training_features). These compute both phase errors in one pass,
since the references do not depend on the error.

The seed (default 42) draws the trials of each fold of the 5-fold CV (folds()), the
protocol's only random draw: the references and the classifiers are deterministic given
the folds. kfold_session_features takes another seed to repeat the leak-free 5-fold
protocol with other folds (features.py --folds --seed N), cached apart (_kfold_seedN).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Tuple

import mne
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from inner_speech.trials import subject_trials

mne.set_log_level('ERROR')

SUBJECTS: Tuple[int, ...] = tuple(range(1, 11))
SESSIONS: Tuple[int, ...] = (1, 2, 3)
SFREQ: float = 256.0
# Epoch time, t = 0 at the cue: the action interval is 0.5-3.0 s (the paper's 1.0-3.5 s
# counts from the start of the trial, 0.5 s before the cue), and the paper drops its
# first 0.5 s, keeping 1.0-3.0 s.
TMIN, TMAX = 0.5, 3.0
INTEREST_T0: float = 1.0
FREQS: np.ndarray = np.logspace(np.log10(0.5), np.log10(100.0), 300)
N_CYCLES: np.ndarray = FREQS / 2.0
N_TOP: int = 15
N_WORDS: int = 4
BATCH_SIZE: int = 20
TEST_SIZE: float = 0.3
N_FOLDS: int = 5                # the paper's stratified 5-fold CV (shuffled, seed 42), as leaky.py
CROSS_FIT_FOLDS: int = 5
CROSS_FIT_BATCH_SIZE: int = 5   # smaller batches: each process also holds the folds' and words' sums
SEED: int = 42
N_JOBS: int = 4
CACHE_DIR: Path = Path(__file__).parent / '.cache'
OFFSET: int = int(round((INTEREST_T0 - TMIN) * SFREQ))

References = Tuple[np.ndarray, np.ndarray, np.ndarray]
PhaseError = Literal['circular', 'relative']
PHASE_ERRORS: Tuple[str, ...] = ('circular', 'relative')


def phase_error(phase: np.ndarray, ref_phase: np.ndarray, error: PhaseError) -> np.ndarray:
    """'circular': 1 - cos(phase - ref). 'relative': the paper's eq. (2), |(phase - ref) / ref|."""
    if error == 'circular':
        return 1.0 - np.cos(phase - ref_phase)
    with np.errstate(divide='ignore', invalid='ignore'):
        relative: np.ndarray = np.abs((phase - ref_phase) / ref_phase)
    return np.nan_to_num(relative, nan=0.0, posinf=np.finfo(np.float32).max)


def cache_suffix(error: PhaseError) -> str:
    return '' if error == 'circular' else f'_{error}'


def morlet(X: np.ndarray) -> np.ndarray:
    """(trials, channels, times) -> complex (trials, channels, 300, times from 1.0 s after the cue)."""
    return mne.time_frequency.tfr_array_morlet(
        X.astype(np.float64), sfreq=SFREQ, freqs=FREQS, n_cycles=N_CYCLES, output='complex', n_jobs=N_JOBS, verbose=False,
    )[..., OFFSET:]


def _top_references(itc: np.ndarray, mean_phase: np.ndarray) -> References:
    """One word's references from its ITC and mean phase, (channels, freqs, times): per
    channel the N_TOP points of highest ITC, their indices and mean phases."""
    n_channels, n_times = itc.shape[0], itc.shape[-1]
    top: np.ndarray = np.argsort(itc.reshape(n_channels, -1), axis=1)[:, ::-1][:, :N_TOP]
    freq_idx, time_idx = np.unravel_index(top, (len(FREQS), n_times))
    return freq_idx, time_idx, np.take_along_axis(mean_phase.reshape(n_channels, -1), top, axis=1)


def _stack_words(per_word: List[References]) -> References:
    """The words' references side by side, (channels, N_WORDS * N_TOP) each."""
    return tuple(np.stack([refs[i] for refs in per_word], axis=1).reshape(per_word[0][i].shape[0], -1) for i in range(3))


def references(X: np.ndarray, y: np.ndarray, reference: np.ndarray) -> References:
    """(frequency index, time index, phase) of the 60 references per channel, from the trials in `reference`."""
    per_word: List[References] = []
    for word in range(N_WORDS):
        tfr: np.ndarray = morlet(X[(y == word) & reference])
        itc: np.ndarray = np.abs(np.mean(tfr / np.abs(tfr), axis=0))
        mean_phase: np.ndarray = np.angle(np.mean(np.exp(1j * np.angle(tfr)), axis=0))
        del tfr
        per_word.append(_top_references(itc, mean_phase))
    return _stack_words(per_word)


def trial_features(phase_batch: np.ndarray, refs: References, error: PhaseError = 'circular') -> np.ndarray:
    freq_idx, time_idx, ref_phase = refs
    n_trials, n_channels = phase_batch.shape[:2]
    X = np.zeros((n_trials, n_channels, N_TOP, 3), dtype=np.float32)
    for ch in range(n_channels):
        errors: np.ndarray = phase_error(phase_batch[:, ch, freq_idx[ch], time_idx[ch]], ref_phase[ch][None, :], error)
        best: np.ndarray = np.argsort(errors, axis=1)[:, :N_TOP]
        X[:, ch, :, 0] = FREQS[freq_idx[ch][best]]
        X[:, ch, :, 1] = TMIN + (time_idx[ch][best] + OFFSET) / SFREQ
        X[:, ch, :, 2] = np.take_along_axis(errors, best, axis=1)
    return X.reshape(n_trials, -1)


def session_features(subject: int, session: int, error: PhaseError = 'circular') -> Dict[str, np.ndarray]:
    """
    X_leaky: references from all trials. X_leak_free: references from the training
    trials of the stratified 70/30 split (seed 42) given by train_idx / test_idx.
    """
    path: Path = CACHE_DIR / f'sub-{subject:02d}_ses-{session:02d}{cache_suffix(error)}.npz'
    if path.exists():
        return dict(np.load(path))
    # EMG-flagged trials are removed (the engine reader's default; the dataset keeps them and
    # leaves the choice to its users, and the paper does not say).
    X_raw, y, _ = subject_trials(subject, TMIN, TMAX, condition=1, sessions=(session,))
    n_trials: int = len(y)
    train_idx, test_idx = train_test_split(np.arange(n_trials), test_size=TEST_SIZE, stratify=y, random_state=SEED)
    train = np.zeros(n_trials, dtype=bool)
    train[train_idx] = True
    refs_all: References = references(X_raw, y, np.ones(n_trials, dtype=bool))
    refs_train: References = references(X_raw, y, train)
    leaky, leak_free = [], []
    for start in range(0, n_trials, BATCH_SIZE):
        phase_batch: np.ndarray = np.angle(morlet(X_raw[start:start + BATCH_SIZE]))
        leaky.append(trial_features(phase_batch, refs_all, error))
        leak_free.append(trial_features(phase_batch, refs_train, error))
        del phase_batch
    features = {'X_leaky': np.concatenate(leaky), 'X_leak_free': np.concatenate(leak_free), 'y': y,
                'train_idx': train_idx, 'test_idx': test_idx}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, **features)
    return features


def folds(y: np.ndarray, seed: int = SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) of the paper's stratified 5-fold CV of a session's trials
    (shuffled, seed 42 by default): leaky.py's folds and the site's IntraSubjectKFoldEvaluator's."""
    return list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y))


def seed_suffix(seed: int) -> str:
    """'' for the default seed (the paper's files), '_seed43' for seed 43."""
    return '' if seed == SEED else f'_seed{seed}'


def _cache_paths(subject: int, session: int, name: str) -> Dict[str, Path]:
    """{phase error: cache file} of the variant `name` (e.g. '_kfold', '_kfold_seed43')."""
    return {error: CACHE_DIR / f'sub-{subject:02d}_ses-{session:02d}{name}{cache_suffix(error)}.npz' for error in PHASE_ERRORS}


def _save_missing(paths: Dict[str, Path], arrays: Dict[str, Dict[str, np.ndarray]]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for error, path in paths.items():
        if not path.exists():
            np.savez(path, **arrays[error])


def kfold_session_features(subject: int, session: int, error: PhaseError = 'circular', seed: int = SEED) -> Dict[str, np.ndarray]:
    """
    Leak-free in the paper's 5-fold CV (folds()): X (N_FOLDS, trials, features), row k every
    trial measured against references from fold k's training trials only; y; test_fold, each
    trial's test fold. Both phase errors are computed and cached in one pass.
    """
    paths: Dict[str, Path] = _cache_paths(subject, session, '_kfold' + seed_suffix(seed))
    if not paths[error].exists():
        X_raw, y, _ = subject_trials(subject, TMIN, TMAX, condition=1, sessions=(session,))
        test_fold: np.ndarray = np.zeros(len(y), dtype=np.int64)
        refs: List[References] = []
        for k, (train_idx, test_idx) in enumerate(folds(y, seed)):
            test_fold[test_idx] = k
            train: np.ndarray = np.zeros(len(y), dtype=bool)
            train[train_idx] = True
            refs.append(references(X_raw, y, train))
        X: Dict[str, np.ndarray] = {e: np.zeros((N_FOLDS, len(y), X_raw.shape[1] * N_TOP * 3), dtype=np.float32)
                                    for e in PHASE_ERRORS}
        for start in range(0, len(y), BATCH_SIZE):
            phase_batch: np.ndarray = np.angle(morlet(X_raw[start:start + BATCH_SIZE]))
            for k, fold_refs in enumerate(refs):
                for e in PHASE_ERRORS:
                    X[e][k, start:start + BATCH_SIZE] = trial_features(phase_batch, fold_refs, e)
            del phase_batch
        _save_missing(paths, {e: {'X': X[e], 'y': y, 'test_fold': test_fold} for e in PHASE_ERRORS})
    return dict(np.load(paths[error]))


def _cross_fitted(X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, np.ndarray]:
    """
    The training trials' leak-free features, cross-fitted, per phase error: the training
    trials (rows of X_train, in that order) fall into CROSS_FIT_FOLDS stratified folds
    (shuffled, seed 42), and each fold is measured against references from the other folds'
    trials only. Like a test trial against the training trials' references, no trial is
    measured against references it helped build. Two passes over the training trials: the
    first sums each fold's and word's unit phasors (any set of folds' ITC and mean phase
    follow from the sums), the second measures each trial against its fold's references.
    """
    fold: np.ndarray = np.zeros(len(y_train), dtype=np.int64)
    splits = StratifiedKFold(n_splits=CROSS_FIT_FOLDS, shuffle=True, random_state=SEED).split(X_train, y_train)
    for k, (_, held_out) in enumerate(splits):
        fold[held_out] = k
    sums, counts = None, np.zeros((CROSS_FIT_FOLDS, N_WORDS), dtype=np.int64)
    for start in range(0, len(y_train), CROSS_FIT_BATCH_SIZE):
        unit: np.ndarray = morlet(X_train[start:start + CROSS_FIT_BATCH_SIZE])
        unit /= np.abs(unit)
        if sums is None:
            sums = np.zeros((CROSS_FIT_FOLDS, N_WORDS, *unit.shape[1:]), dtype=np.complex128)
        batch = slice(start, start + CROSS_FIT_BATCH_SIZE)
        for i, (k, word) in enumerate(zip(fold[batch], y_train[batch])):
            sums[k, word] += unit[i]
            counts[k, word] += 1
        del unit
    refs: List[References] = []
    for k in range(CROSS_FIT_FOLDS):
        others: np.ndarray = np.arange(CROSS_FIT_FOLDS) != k
        mean: np.ndarray = sums[others].sum(axis=0) / counts[others].sum(axis=0)[:, None, None, None]
        refs.append(_stack_words([_top_references(np.abs(mean[w]), np.angle(mean[w])) for w in range(N_WORDS)]))
    del sums
    X: Dict[str, np.ndarray] = {e: np.zeros((len(y_train), X_train.shape[1] * N_TOP * 3), dtype=np.float32)
                                for e in PHASE_ERRORS}
    for start in range(0, len(y_train), CROSS_FIT_BATCH_SIZE):
        phase_batch: np.ndarray = np.angle(morlet(X_train[start:start + CROSS_FIT_BATCH_SIZE]))
        batch_fold: np.ndarray = fold[start:start + CROSS_FIT_BATCH_SIZE]
        for k in np.unique(batch_fold):
            for e in PHASE_ERRORS:
                X[e][start + np.flatnonzero(batch_fold == k)] = trial_features(phase_batch[batch_fold == k], refs[k], e)
        del phase_batch
    return X


def cross_fitted_training_features(subject: int, session: int, error: PhaseError = 'circular') -> np.ndarray:
    """The 70/30 split's training trials (train_idx, in that order), cross-fitted (_cross_fitted).
    Both phase errors are computed and cached in one pass."""
    paths: Dict[str, Path] = _cache_paths(subject, session, '_cross_fit')
    if not paths[error].exists():
        train_idx: np.ndarray = session_features(subject, session, error)['train_idx']
        X_raw, y, _ = subject_trials(subject, TMIN, TMAX, condition=1, sessions=(session,))
        X: Dict[str, np.ndarray] = _cross_fitted(X_raw[train_idx], y[train_idx])
        _save_missing(paths, {e: {'X': X[e]} for e in PHASE_ERRORS})
    return np.load(paths[error])['X']


def kfold_cross_fitted_training_features(subject: int, session: int, error: PhaseError = 'circular') -> np.ndarray:
    """
    (N_FOLDS, trials, features): row k holds fold k's training trials cross-fitted within
    those trials (_cross_fitted), at their own indices; its test rows stay 0 (their features
    are kfold_session_features'). Both phase errors are computed and cached in one pass.
    """
    paths: Dict[str, Path] = _cache_paths(subject, session, '_kfold_cross_fit')
    if not paths[error].exists():
        X_raw, y, _ = subject_trials(subject, TMIN, TMAX, condition=1, sessions=(session,))
        X: Dict[str, np.ndarray] = {e: np.zeros((N_FOLDS, len(y), X_raw.shape[1] * N_TOP * 3), dtype=np.float32)
                                    for e in PHASE_ERRORS}
        for k, (train_idx, _) in enumerate(folds(y)):
            fold_X: Dict[str, np.ndarray] = _cross_fitted(X_raw[train_idx], y[train_idx])
            for e in PHASE_ERRORS:
                X[e][k, train_idx] = fold_X[e]
        _save_missing(paths, {e: {'X': X[e]} for e in PHASE_ERRORS})
    return np.load(paths[error])['X']


def main() -> None:
    """Computes every session's features in parallel, one process per session (--cross-fit:
    the training trials' cross-fitted features instead; --error relative: the paper's eq. (2);
    --folds: the paper's 5-fold CV instead of the 70/30 split, both errors at once; --seed:
    other folds for --folds, default 42)."""
    import argparse
    from itertools import product

    from joblib import Parallel, delayed

    parser = argparse.ArgumentParser()
    parser.add_argument('--cross-fit', action='store_true', help="the training trials' cross-fitted features")
    parser.add_argument('--error', choices=PHASE_ERRORS, default='circular', help='phase error (default circular)')
    parser.add_argument('--folds', action='store_true', help="the paper's 5-fold CV instead of the 70/30 split")
    parser.add_argument('--jobs', type=int, default=4, help='sessions computed at once (default 4)')
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the 5-fold CV, --folds only (default 42)')
    args = parser.parse_args()
    if args.seed != SEED and (not args.folds or args.cross_fit):
        parser.error('--seed repeats the leak-free 5-fold protocol: it needs --folds, without --cross-fit')
    if args.folds:
        compute = kfold_cross_fitted_training_features if args.cross_fit else kfold_session_features
    else:
        compute = cross_fitted_training_features if args.cross_fit else session_features
    seed: Dict[str, int] = {'seed': args.seed} if args.seed != SEED else {}
    Parallel(n_jobs=args.jobs, verbose=5)(delayed(compute)(s, ses, args.error, **seed) for s, ses in product(SUBJECTS, SESSIONS))


if __name__ == '__main__':
    main()
