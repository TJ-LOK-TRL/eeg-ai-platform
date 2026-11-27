"""
Does a site run equal the engine's run of the spec the site compiled for it? For each model:
the site run (results/site_run.json -> the run's stored results) against
results/engine_site_spec.json, subject by subject (exact equality of accuracies); and the
same for a variant config's run (e.g. site_run_online.json, engine_site_spec_online.json)
and for each repetition (variants.py: site_run_seed43.json, site_run_online_seed43.json,
site_run_block0.json, ...). Each line also gives how long the site run took on its worker and
how long the engine run of its spec took; the last line, the median of what the site adds over
the seed repetitions (the paper's 40 runs, variants with _seedN).

    python paper/experiments/motor_imagery/compare_site_engine.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import List, Tuple

from site_results import site_results, site_run_seconds

HERE: Path = Path(__file__).parent
MODELS = ('shallowconvnet', 'eegnet', 'sccnet', 'ifnet', 'eeg_simpleconv')


def main() -> None:
    seconds: List[Tuple[float, float]] = []   # (site, engine) of each seed repetition
    for model in MODELS:
        results: Path = HERE / model / 'results'
        variants = sorted(path.name[len('site_run'):-len('.json')] for path in results.glob('site_run*.json'))
        if not variants:
            print(f'{model}: not yet run')
    for model, variant in ((model, variant) for model in MODELS
                           for variant in sorted(p.name[len('site_run'):-len('.json')] for p in (HERE / model / 'results').glob('site_run*.json'))):
        results = HERE / model / 'results'
        run_file, engine_file = results / f'site_run{variant}.json', results / f'engine_site_spec{variant}.json'
        if not engine_file.exists():
            print(f'{model}{variant}: engine run of the site spec not yet done')
            continue
        name: str = model + variant
        run_id: int = json.loads(run_file.read_text())['run_id']
        site = site_results(run_id)
        if site is None:
            print(f'{name}: site run not finished')
            continue
        engine_run = json.loads(engine_file.read_text())
        engine = engine_run['results'][0]
        same = {s: site['per_subject_results'][s]['accuracy'] == engine['per_subject_results'][s]['accuracy']
                for s in site['per_subject_results']}
        site_seconds, engine_seconds = site_run_seconds(run_id), float(engine_run['seconds'])
        assert site_seconds is not None, f'run {run_id} is done but has no start or end time'
        print(f"{name}: site {site['accuracy_mean']:.4f}  engine {engine['accuracy_mean']:.4f}  "
              f'identical subjects {sum(same.values())}/{len(same)}  (site {site_seconds:.0f} s, engine {engine_seconds:.0f} s)')
        if '_seed' in variant:
            seconds.append((site_seconds, engine_seconds))
    if seconds:
        print(f'time, the {len(seconds)} seed repetitions: the site adds a median of '
              f'{statistics.median(site - engine for site, engine in seconds):.1f} s (from {min(site - engine for site, engine in seconds):.0f} '
              f'to {max(site - engine for site, engine in seconds):.0f} s) to runs whose median is '
              f'{statistics.median(site for site, _ in seconds):.0f} s on the site and {statistics.median(engine for _, engine in seconds):.0f} s in the engine')


if __name__ == '__main__':
    main()
