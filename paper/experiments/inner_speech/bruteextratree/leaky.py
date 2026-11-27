"""
BruteExtraTree (Radwan et al. 2025, reported 46.6%) with the released notebook's
protocol: the seed is chosen by its accuracy on the test split, and that accuracy
is the reported one. The notebook repeats the search twice and averages the two
best test accuracies; so does this (seeds 0-2499, then 2500-4999).

    python paper/experiments/inner_speech/bruteextratree/leaky.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from joblib import Parallel, delayed

from common import N_SEEDS, SUBJECTS, best_seed, subject_split
from provenance import engine_commit

OUT: Path = Path(__file__).parent / 'results' / 'leaky.json'


REPEATS: int = 2


def run_subject(subject: int) -> Tuple[int, float, int]:
    X_train, X_test, y_train, y_test = subject_split(subject)
    found = [best_seed(X_train, y_train, X_test, y_test, range(r * N_SEEDS, (r + 1) * N_SEEDS)) for r in range(REPEATS)]
    return subject, float(np.mean([accuracy for _, accuracy in found])), found[0][0]


def main() -> None:
    started: float = time.perf_counter()
    rows: List[Tuple[int, float, int]] = Parallel(n_jobs=len(SUBJECTS))(delayed(run_subject)(s) for s in SUBJECTS)
    accuracies: np.ndarray = np.array([acc for _, acc, _ in rows])
    result = {'summary': {'mean': float(accuracies.mean()), 'std': float(accuracies.std()), 'n_seeds': N_SEEDS,
                          'seconds': time.perf_counter() - started},
              'per_subject': {str(s): {'accuracy': acc, 'seed': seed} for s, acc, seed in rows}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'engine_commit': engine_commit(), **result}, indent=2))
    for s, acc, seed in rows:
        print(f'S{s:02d}: {acc:.4f}  seed={seed}')
    print(f"mean {result['summary']['mean']:.4f} +- {result['summary']['std']:.4f}")


if __name__ == '__main__':
    main()
