"""
Table 1's values, every model run as repetitions (variants.py): ShallowConvNet, SCCNet, IFNet and
EEG-SimpleConv over 5 initialisations (seeds 42-46), EEGNet over the same 5 seeds in each of its 3
validation blocks (15 runs). Per subject the mean over the repetitions, then the mean and the (population) standard deviation over subjects;
for the engine's reference class (engine_config*.json) and the site runs (site_run*.json).

    python paper/experiments/motor_imagery/repetitions.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from site_results import site_results

HERE: Path = Path(__file__).parent
# (model, variant suffix, repetition suffixes)
TABLE: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ('shallowconvnet', '', tuple(f'_seed{s}' for s in range(42, 47))),
    ('sccnet', '', tuple(f'_seed{s}' for s in range(42, 47))),
    ('ifnet', '', tuple(f'_seed{s}' for s in range(42, 47))),
    ('eeg_simpleconv', '', tuple(f'_seed{s}' for s in range(42, 47))),
    ('eeg_simpleconv', '_online', tuple(f'_seed{s}' for s in range(42, 47))),
    ('eegnet', '', tuple(f'_seed{s}_block{b}' for s in range(42, 47) for b in range(3))),
)


def engine_subjects(path: Path) -> Optional[Dict[str, float]]:
    if not path.exists():
        return None
    return {s: r['accuracy'] for s, r in json.loads(path.read_text())['results'][0]['per_subject_results'].items()}


def site_subjects(path: Path) -> Optional[Dict[str, float]]:
    if not path.exists():
        return None
    site = site_results(json.loads(path.read_text())['run_id'])
    return None if site is None else {s: r['accuracy'] for s, r in site['per_subject_results'].items()}


def summary(runs: List[Optional[Dict[str, float]]]) -> str:
    if any(run is None for run in runs):
        return f'{sum(run is not None for run in runs)}/{len(runs)} done'
    per_subject = np.array([[run[s] for s in sorted(runs[0], key=int)] for run in runs]).mean(axis=0)
    means = '  '.join(f'{np.mean(list(run.values())) * 100:.2f}' for run in runs)
    return f'{per_subject.mean() * 100:.2f} +- {per_subject.std() * 100:.2f}   (repetitions: {means})'


def main() -> None:
    for model, variant, repetitions in TABLE:
        results: Path = HERE / model / 'results'
        print(f'{model}{variant}')
        print(f'  engine:   {summary([engine_subjects(results / f"engine_config{variant}{r}.json") for r in repetitions])}')
        print(f'  platform: {summary([site_subjects(results / f"site_run{variant}{r}.json") for r in repetitions])}')


if __name__ == '__main__':
    main()
