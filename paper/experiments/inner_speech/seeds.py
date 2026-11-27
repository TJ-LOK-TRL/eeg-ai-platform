"""
Table 2's studies over seeds 42-46: what each seed draws differs by study (the folds in Motif
Synchronization and ITC; the leak-free dev split of BruteExtraTree; the training of NetTraST and
its leak-free validation split, its train/test split being the notebook's; folds, validation
trials and training in the BiLSTM). BruteExtraTree's leaky protocol has no draw left to vary:
its split is the notebook's and its tree seeds are the method's own search. Per study and
protocol: each seed's mean over subjects (or ITC's subject-sessions), then the mean, the
(population) standard deviation and the range over the seeds; and Table 2's value, as Table 1's
(motor_imagery/repetitions.py): per subject the mean over the seeds, then the mean and the
(population) standard deviation over subjects. The BiLSTM's value is each seed's best size on
the test folds (an upper bound), over both tasks for Table 2, averaged over the seeds. A seed
not yet run is listed as missing. The site's columns stay a single run (seed 42), compared with
the script's run of the same seed by compare_site_script.py.

    python paper/experiments/inner_speech/seeds.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

HERE: Path = Path(__file__).parent
SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
Json = Dict[str, Any]


def seed_file(folder: str, stem: str, seed: int, default_unsuffixed: bool = True) -> Path:
    """A seed's result file: the seed-42 file has no suffix where the script predates --seed."""
    suffix: str = '' if default_unsuffixed and seed == 42 else f'_seed{seed}'
    return HERE / folder / 'results' / f'{stem}{suffix}.json'


def summary_mean(key: str) -> Callable[[Json], float]:
    return lambda result: float(result['summary'][key])


def best_size(task: Optional[str]) -> Callable[[Json], float]:
    """The BiLSTM's best size on the test folds (Table 2's upper bound), per task (None: either)."""
    return lambda result: max(float(row['mean']) for row in result['grid'] if task is None or row['task'] == task)


def per_unit(group: str, key: Optional[str]) -> Callable[[Json], Dict[str, float]]:
    """Each subject's (or ITC's subject-session's) accuracy in a result file."""
    return lambda result: {unit: float(row[key] if key else row) for unit, row in result[group].items()}


Value = Callable[[Json], float]
Units = Optional[Callable[[Json], Dict[str, float]]]
# (study, protocol, folder, file stem, seed 42 unsuffixed, value, per-unit accuracies or None)
ROWS: Tuple[Tuple[str, str, str, str, bool, Value, Units], ...] = (
    ('Motif Synchronization', 'leaky', 'motif_sync', 'leaky_all_trials_every_k', True, summary_mean('mean'),
     per_unit('per_subject', 'accuracy')),
    ('Motif Synchronization', 'leak-free', 'motif_sync', 'leak_free', True, summary_mean('mean'),
     per_unit('per_subject', 'accuracy')),
    ('ITC, SVM', 'leaky', 'itc', 'leaky_relative', True, summary_mean('svm_mean'), per_unit('per_session', 'svm')),
    ('ITC, SVM', 'leak-free', 'itc', 'leak_free_kfold_relative', True, summary_mean('svm_mean'),
     per_unit('per_session', 'svm')),
    ('BruteExtraTree', 'leak-free', 'bruteextratree', 'leak_free', True, summary_mean('test_mean'),
     per_unit('per_subject', 'test')),
    ('NetTraST', 'leaky', 'nettrast', 'leaky_notebook', False, summary_mean('mean'), per_unit('per_subject', 'test')),
    ('NetTraST', 'leak-free', 'nettrast', 'leak_free_notebook', False, summary_mean('mean'),
     per_unit('per_subject', 'test')),
    ('NetTraST', 'leak-free, validation', 'nettrast', 'leak_free_notebook', False, summary_mean('val_mean'), None),
    ('BiLSTM', 'pooled, best size', 'bilstm', 'grid', True, best_size('pooled'), None),
    ('BiLSTM', 'inner, best size', 'bilstm', 'grid', True, best_size('inner'), None),
    ('BiLSTM', 'either task, best size', 'bilstm', 'grid', True, best_size(None), None),
)


def table_value(results: List[Json], units: Callable[[Json], Dict[str, float]]) -> str:
    """Per unit the mean over the seeds, then the mean and the (population) std over units."""
    per_seed: List[Dict[str, float]] = [units(result) for result in results]
    names: List[str] = list(per_seed[0])
    means: np.ndarray = np.array([np.mean([seed[name] for seed in per_seed]) for name in names]) * 100
    return f'table {means.mean():.1f} +- {means.std():.1f} over {len(names)}'


def main() -> None:
    for study, protocol, folder, stem, unsuffixed, value, units in ROWS:
        results: Dict[int, Optional[Json]] = {}
        for seed in SEEDS:
            path: Path = seed_file(folder, stem, seed, unsuffixed)
            results[seed] = json.loads(path.read_text()) if path.exists() else None
        values: Dict[int, Optional[float]] = {seed: None if r is None else value(r) * 100 for seed, r in results.items()}
        done: List[float] = [v for v in values.values() if v is not None]
        per_seed: str = '  '.join(f'{seed}: ' + ('missing' if v is None else f'{v:.1f}') for seed, v in values.items())
        complete: bool = len(done) == len(SEEDS)
        overall: str = (f'mean {np.mean(done):.1f} +- {np.std(done):.1f}, range {min(done):.1f}-{max(done):.1f}'
                        if complete else f'{len(done)}/{len(SEEDS)} seeds done')
        if complete and units is not None:
            overall += '; ' + table_value([r for r in results.values() if r is not None], units)
        print(f'{study:22s} {protocol:22s} {overall}\n{"":45s}{per_seed}')


if __name__ == '__main__':
    main()
