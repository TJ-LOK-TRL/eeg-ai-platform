"""
BruteExtraTree (Radwan et al. 2025): what the seed search selects among. In the
leak-free split (leak_free.py), every one of the 2,500 seeds' trees is scored on the
dev split and on the test split. Per subject: the trees' mean test accuracy, the
correlation of dev and test accuracy across seeds, and the test accuracy of the seed
the dev split chooses; over subjects, the standard deviation of the 10-subject mean
accuracy of one tree drawn at random per subject, and of the mean of two (leak_free.py
averages two searches, like the notebook). --seed draws the dev split, as leak_free.py's
(default 42; another seed writes its own file, e.g. seed_spread_seed43.json).

    python paper/experiments/inner_speech/bruteextratree/seed_spread.py [--seed N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import ExtraTreeClassifier

from common import DEV_SIZE, N_SEEDS, SEED, SUBJECTS, subject_split
from provenance import engine_commit

RESULTS: Path = Path(__file__).parent / 'results'


def run_subject(subject: int, dev_seed: int) -> Dict[str, object]:
    X_train, X_test, y_train, y_test = subject_split(subject)
    X_fit, X_dev, y_fit, y_dev = train_test_split(X_train, y_train, test_size=DEV_SIZE, random_state=dev_seed, stratify=y_train)
    scaler = StandardScaler().fit(X_fit)
    X_fit_s, X_dev_s, X_test_s = scaler.transform(X_fit), scaler.transform(X_dev), scaler.transform(X_test)
    dev, test = np.zeros(N_SEEDS), np.zeros(N_SEEDS)
    for seed in range(N_SEEDS):
        fitted = ExtraTreeClassifier(random_state=seed).fit(X_fit_s, y_fit)
        dev[seed], test[seed] = np.mean(fitted.predict(X_dev_s) == y_dev), np.mean(fitted.predict(X_test_s) == y_test)
    chosen: int = int(np.argmax(dev))  # first one on ties, as common.best_seed
    return {'subject': subject, 'test_mean': float(test.mean()), 'test_var': float(test.var()),
            'dev_test_correlation': float(np.corrcoef(dev, test)[0, 1]), 'chosen_seed': chosen,
            'chosen_dev': float(dev[chosen]), 'chosen_test': float(test[chosen])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the dev split (default 42)')
    args = parser.parse_args()
    out: Path = RESULTS / ('seed_spread' + ('' if args.seed == SEED else f'_seed{args.seed}') + '.json')
    started: float = time.perf_counter()
    rows: List[Dict[str, object]] = Parallel(n_jobs=len(SUBJECTS))(delayed(run_subject)(s, args.seed) for s in SUBJECTS)
    test_means = np.array([row['test_mean'] for row in rows])
    correlations = np.array([row['dev_test_correlation'] for row in rows])
    summary = {
        'test_mean_over_trees': float(test_means.mean()),
        'max_abs_dev_test_correlation': float(np.abs(correlations).max()),
        'one_random_tree_mean_sd': float(np.sqrt(sum(row['test_var'] for row in rows)) / len(rows)),
        'two_random_trees_mean_sd': float(np.sqrt(sum(row['test_var'] for row in rows) / 2) / len(rows)),
        'chosen_test_mean': float(np.mean([row['chosen_test'] for row in rows])),
        'n_seeds': N_SEEDS, 'seconds': time.perf_counter() - started,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), 'summary': summary,
                               'per_subject': {str(row['subject']): row for row in rows}}, indent=2))
    for row in rows:
        print(f"S{row['subject']:02d}: trees {row['test_mean']:.4f}  r(dev, test) {row['dev_test_correlation']:+.3f}  "
              f"chosen seed {row['chosen_seed']}: dev {row['chosen_dev']:.4f} test {row['chosen_test']:.4f}")
    print(f"trees {summary['test_mean_over_trees']:.4f}  max |r| {summary['max_abs_dev_test_correlation']:.3f}  "
          f"one random tree per subject: mean sd {summary['one_random_tree_mean_sd']:.4f}  "
          f"two: {summary['two_random_trees_mean_sd']:.4f}  chosen {summary['chosen_test_mean']:.4f}")


if __name__ == '__main__':
    main()
