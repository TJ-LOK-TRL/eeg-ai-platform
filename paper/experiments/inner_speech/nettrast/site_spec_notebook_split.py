"""
The site's NetTraST experiment with the notebook's split. The experiment the site compiled
for site run 90 (results/site/before_notebook_split/notebook_spec.json) runs directly in the engine, its evaluator
replaced by NotebookSplitEvaluator: per subject an unstratified 80/20 train/test split with
random_state=1 (the notebook's, also leaky.py's and leak_free.py's), then an unstratified
20% validation split of the training trials with random_state=1 (as leak_free.py --seed 1). Written
while the engine's IntraSubjectFixedEvaluator stratified both splits. The engine now offers
the unstratified split, and the paper's NetTraST site run (results/site/notebook_run.json)
runs it through the site's run queue (site/inner_speech_experiments.py).

Each subject trains from the experiment's seed, set again when the subject starts, so that
subjects can run in separate processes. Before training, a subject's trials are checked to be
common.load_subject's, in the same order, so the split picks the same trials as the scripts
(subject 3 has 180 trials here, 220 in the notebook's data: see common.py).

    python paper/experiments/inner_speech/nettrast/site_spec_notebook_split.py --subject 1 [--seed 42]
    python paper/experiments/inner_speech/nettrast/site_spec_notebook_split.py --summary [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from common import EPOCH_TMIN, FS, SEED as NOTEBOOK_RANDOM_STATE, SUBJECTS, load_subject
from provenance import engine_commit
from src.evaluation.evaluators.execution import execute_run
from src.evaluation.evaluators.intra_fixed import IntraSubjectFixedEvaluator
from src.evaluation.evaluators.holdout_split import HoldoutSplit, HoldoutTrials
from src.evaluation.results import SubjectResult
from src.evaluation.yaml.loader import EvaluationConfig
from src.experiments.yaml.loader import ExperimentYamlLoader
from src.utils.setup_seed import set_global_seed

HERE: Path = Path(__file__).parent
SPEC: Path = HERE / 'results' / 'site' / 'before_notebook_split' / 'notebook_spec.json'   # site run 90's
OUT: Path = HERE / 'results' / 'site_spec_notebook_split'
SITE_SEED: int = 42           # the site run's seed (the engine's default)
WINDOW_START: float = 1.0     # the spec's trials start 1.0 s after the cue
CUE: float = 0.0              # the cue, in the notebook's epoch times (which start at EPOCH_TMIN)
ENGINE_TO_NOTEBOOK: float = 1e-3   # microvolts (ToMicrovolts) to the notebook's volts x 1000
TEST_TRIALS: Dict[int, List[int]] = {}   # each subject's test trials, positions among its trials


@dataclass
class UnstratifiedValidation(HoldoutSplit):
    """A random fraction of the training trials, unstratified, as leak_free.py's train_test_split."""

    def split(self, trials: HoldoutTrials, ratio: float, random_state: int) -> Tuple[np.ndarray, np.ndarray]:
        train, val = train_test_split(np.arange(len(trials.y)), test_size=ratio, random_state=random_state)
        return train, val


def check_notebook_trials(subject: int, X: np.ndarray, y: np.ndarray) -> None:
    """The engine's trials of a subject are common.load_subject's, in the same order and window."""
    X_nb, y_nb = load_subject(subject)
    assert np.array_equal(y, y_nb), f'S{subject}: labels or their order differ from the notebook loader'
    start: int = int(round((CUE + WINDOW_START - EPOCH_TMIN) * FS))
    window: np.ndarray = X_nb[:, :, start:start + X.shape[2]]
    assert window.shape == X.shape, f'S{subject}: {X.shape} against {window.shape}'
    assert np.allclose(X * ENGINE_TO_NOTEBOOK, window, rtol=1e-4, atol=1e-6), f'S{subject}: signals differ from the notebook loader'


@dataclass
class NotebookSplitEvaluator(IntraSubjectFixedEvaluator):
    """IntraSubjectFixedEvaluator with the notebook's unstratified splits; each subject trains from training_seed."""
    random_state:     int             = NOTEBOOK_RANDOM_STATE
    validation_split: HoldoutSplit = field(default_factory=UnstratifiedValidation)
    training_seed:    int             = SITE_SEED

    def _run_subject(self, subj: int, subj_idx: int, n_subjects: int) -> Optional[SubjectResult]:
        mask           = self.subject_ids == subj
        X_subj, y_subj = self.X[mask], self.y[mask]
        check_notebook_trials(subj, X_subj, y_subj)
        set_global_seed(self.training_seed)

        X_train, X_test, y_train, y_test, g_train, g_test, i_train, i_test = train_test_split(
            X_subj, y_subj, self._groups(mask), np.flatnonzero(mask),
            test_size=    self.test_ratio,
            random_state= self.random_state,
        )
        TEST_TRIALS[subj] = sorted(int(i) for i in np.searchsorted(np.flatnonzero(mask), i_test))
        X_train, y_train, X_val, y_val, X_test, y_test = self._preprocess_split(
            X_train, y_train, X_test, y_test, validation_ratio=self.validation_ratio,
            groups_train=g_train, groups_test=g_test, train_index=i_train,
        )
        score, y_pred, y_true, fit_info = execute_run(
            model=        self.model.clone(),
            X_train=      X_train,
            y_train=      y_train,
            X_val=        X_val,
            y_val=        y_val,
            X_test=       X_test,
            y_test=       y_test,
            random_state= self.random_state,
        )
        if len(y_pred) == 0:
            return None
        return SubjectResult(
            subject_id= subj,
            y_true=     y_true.tolist(),
            y_pred=     y_pred.tolist(),
            accuracy=   score,
            folds=      [{'fold': 0, 'accuracy': score, 'fit_info': fit_info}],
        )


def subject_file(seed: int, subject: int) -> Path:
    return OUT / f'seed{seed}' / f'subject{subject}.json'


def run_subject(subject: int, seed: int) -> None:
    config: Dict[str, Any] = json.loads(SPEC.read_text())
    config['dataset']['InnerSpeech']['subjects'] = [subject]
    experiment = ExperimentYamlLoader.load(config)
    experiment.seed = seed
    (site_evaluation,) = experiment.evaluations
    assert site_evaluation.cls is IntraSubjectFixedEvaluator, site_evaluation.describe()
    assert site_evaluation.params == {'test_ratio': 0.2, 'validation_ratio': 0.2}, site_evaluation.describe()
    evaluation = EvaluationConfig(cls=NotebookSplitEvaluator, params={**site_evaluation.params, 'training_seed': seed})
    experiment.evaluations = [evaluation]

    started: float = time.perf_counter()
    result = experiment.run()[0].per_subject_results[subject]
    out: Path = subject_file(seed, subject)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        'engine_commit': engine_commit(), 'subject': subject, 'seed': seed, 'accuracy': result.accuracy,
        'fit_info': result.folds[0]['fit_info'], 'n_test': len(TEST_TRIALS[subject]),
        'test_trials': TEST_TRIALS[subject], 'seconds': time.perf_counter() - started,
    }, indent=1, default=float))
    print(f'S{subject:02d} seed {seed}: {result.accuracy:.4f}', flush=True)


def summary(seed: int) -> None:
    rows: Dict[str, Dict[str, Any]] = {str(s): json.loads(subject_file(seed, s).read_text()) for s in SUBJECTS}
    accs: np.ndarray = np.array([row['accuracy'] for row in rows.values()])
    out: Path = HERE / 'results' / f'engine_site_spec_notebook_split_seed{seed}.json'
    out.write_text(json.dumps({'engine_commit': sorted({row['engine_commit'] for row in rows.values()}),
                               'summary': {'mean': float(accs.mean()), 'std': float(accs.std())},
                               'per_subject': rows}, indent=1))
    print(f'seed {seed}: {accs.mean():.4f} +- {accs.std():.4f}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', type=int, choices=SUBJECTS)
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--seed', type=int, default=SITE_SEED)
    args = parser.parse_args()
    if args.summary:
        summary(args.seed)
    else:
        run_subject(args.subject, args.seed)


if __name__ == '__main__':
    main()
