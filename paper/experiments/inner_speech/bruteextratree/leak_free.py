"""
BruteExtraTree (Radwan et al. 2025) without the leak: the seed (out of 2,500) is
chosen on a dev split carved from the training split (25%, stratified, drawn with
--seed); the chosen tree, as fitted on the rest of the training split (with its scaler),
is scored once on the test split. As the notebook (and leaky.py), the search is done
twice (seeds 0-2499, then 2500-4999) and the two test accuracies are averaged; the
site runs each search as its own run (site/inner_speech_experiments.py). The dev split
is ours, so --seed draws it (default 42, the site's; another seed writes its own file,
e.g. leak_free_seed43.json); the train/test split stays the notebook's.

    python paper/experiments/inner_speech/bruteextratree/leak_free.py [--seed N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from common import DEV_SIZE, N_SEEDS, SEED, SUBJECTS, best_seed, subject_split, tree
from provenance import engine_commit

RESULTS: Path = Path(__file__).parent / 'results'
REPEATS: int = 2

Search = Dict[str, float]


def run_subject(subject: int, dev_seed: int) -> Tuple[int, List[Search]]:
    """Each search's chosen seed, its dev accuracy and its test accuracy."""
    X_train, X_test, y_train, y_test = subject_split(subject)
    X_fit, X_dev, y_fit, y_dev = train_test_split(X_train, y_train, test_size=DEV_SIZE, random_state=dev_seed, stratify=y_train)
    searches: List[Search] = []
    for r in range(REPEATS):
        seed, dev_accuracy = best_seed(X_fit, y_fit, X_dev, y_dev, range(r * N_SEEDS, (r + 1) * N_SEEDS))
        test_accuracy = float(tree(seed).fit(X_fit, y_fit).score(X_test, y_test))
        searches.append({'seed': seed, 'dev': dev_accuracy, 'test': test_accuracy})
    return subject, searches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=SEED, help='the draw of the dev split (default 42)')
    args = parser.parse_args()
    out: Path = RESULTS / ('leak_free' + ('' if args.seed == SEED else f'_seed{args.seed}') + '.json')
    started: float = time.perf_counter()
    rows: List[Tuple[int, List[Search]]] = Parallel(n_jobs=len(SUBJECTS))(delayed(run_subject)(s, args.seed) for s in SUBJECTS)
    test: np.ndarray = np.array([np.mean([search['test'] for search in searches]) for _, searches in rows])
    dev: np.ndarray = np.array([np.mean([search['dev'] for search in searches]) for _, searches in rows])
    summary: Dict[str, float] = {'test_mean': float(test.mean()), 'test_std': float(test.std()), 'dev_mean': float(dev.mean()),
                                 'dev_std': float(dev.std()), 'n_seeds': N_SEEDS, 'searches': REPEATS,
                                 'seconds': time.perf_counter() - started}
    result = {'summary': summary,
              'per_subject': {str(s): {'test': float(t), 'dev': float(d), 'searches': searches}
                              for (s, searches), t, d in zip(rows, test, dev)}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'engine_commit': engine_commit(), **result}, indent=2))
    for (s, searches), t in zip(rows, test):
        print(f"S{s:02d}: test {t:.4f}  seeds={[search['seed'] for search in searches]}")
    print(f"test {test.mean():.4f} +- {test.std():.4f}   dev {dev.mean():.4f} +- {dev.std():.4f}")


if __name__ == '__main__':
    main()
