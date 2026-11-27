"""
Does each leak-free site run equal its reference script, subject by subject? Motif
synchronisation: each subject's accuracy and the K each outer fold chose, against
motif_sync/results/leak_free.json. BruteExtraTree: each of its two searches (site runs
all_run.json and search_2_run.json) against that search in bruteextratree/results/leak_free.json
(chosen seed and test accuracy). ITC: the accuracy of each subject and session (the mean
over the paper's 5 folds, with its relative phase error), against
itc/results/leak_free_kfold_relative.json. BiLSTM: the site and the script train with different
code, so each size only has to agree within seed variation: the gap between the means over
subjects and a paired t-test over subjects, against the inner-speech, per-trial-normalised rows
of bilstm/results/grid.json. The site runs are those of
<study>/results/site/*_run.json (site/inner_speech_experiments.py --start).

    python paper/experiments/inner_speech/compare_site_script.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import ttest_rel

from site_results import site_results

HERE: Path = Path(__file__).parent
Json = Dict[str, Any]


def site_run(study: str, key: str) -> Optional[Json]:
    run_file: Path = HERE / study / 'results' / 'site' / f'{key}_run.json'
    return site_results(json.loads(run_file.read_text())['run_id']) if run_file.exists() else None


def script(study: str, name: str = 'leak_free') -> Json:
    return json.loads((HERE / study / 'results' / f'{name}.json').read_text())


def chosen(subject: Json, param: str) -> List[Any]:
    return [fold['fit_info']['chosen'][param] for fold in subject.get('folds', [])]


def compare_folds(study: str, param: str, script_choices: str) -> None:
    site = site_run(study, 'all')
    if site is None:
        print(f'{study}: site run not finished')
        return
    reference: Json = script(study)['per_subject']
    same_acc = same_choice = 0
    for subject, row in reference.items():
        ours: Json = site['per_subject_results'][subject]
        same_acc += ours['accuracy'] == row.get('accuracy', row.get('test'))
        theirs = row[script_choices] if isinstance(row[script_choices], list) else [row[script_choices]]
        same_choice += chosen(ours, param) == theirs
    print(f'{study}: site {site["accuracy_mean"]:.4f}  script {script(study)["summary"].get("mean", script(study)["summary"].get("test_mean", float("nan"))):.4f}  '
          f'identical accuracy {same_acc}/{len(reference)}, identical choices {same_choice}/{len(reference)}')


def compare_bruteextratree() -> None:
    reference: Json = script('bruteextratree')['per_subject']
    means: List[float] = []
    for search, key in enumerate(('all', 'search_2')):
        site = site_run('bruteextratree', key)
        if site is None:
            print(f'bruteextratree: site run of search {search + 1} not finished')
            return
        same_acc = same_seed = 0
        for subject, row in reference.items():
            ours: Json = site['per_subject_results'][subject]
            same_acc += ours['accuracy'] == row['searches'][search]['test']
            same_seed += chosen(ours, 'clf__random_state') == [row['searches'][search]['seed']]
        means.append(site['accuracy_mean'])
        print(f'bruteextratree search {search + 1}: site {site["accuracy_mean"]:.4f}  '
              f'identical accuracy {same_acc}/{len(reference)}, identical seeds {same_seed}/{len(reference)}')
    print(f'bruteextratree: site mean of the two searches {sum(means) / 2:.4f}  script {script("bruteextratree")["summary"]["test_mean"]:.4f}')


def compare_itc() -> None:
    reference: Json = script('itc', 'leak_free_kfold_relative')['per_session']
    same = total = 0
    for session in (1, 2, 3):
        site = site_run('itc', f'session_{session}')
        if site is None:
            print(f'itc: site run of session {session} not finished')
            return
        for subject, ours in site['per_subject_results'].items():
            total += 1
            same += ours['accuracy'] == reference[f'S{int(subject):02d}-ses{session}']['svm']
    print(f'itc: identical accuracy {same}/{total} subject-sessions')


def compare_bilstm() -> None:
    reference: List[Json] = [row for row in script('bilstm', 'grid')['grid'] if row['task'] == 'inner']
    gaps: List[float] = []
    p_values: List[float] = []
    for row in reference:
        sizes: Dict[str, int] = row['sizes']
        key: str = f"h{sizes['hidden_size']}_l{sizes['num_layers']}_d{sizes['dense_size']}"
        site = site_run('bilstm', key)
        if site is None:
            print(f'bilstm: site run {key} not finished')
            return
        subjects: List[str] = sorted(row['per_subject'], key=int)
        ours: np.ndarray = np.array([site['per_subject_results'][s]['accuracy'] for s in subjects])
        theirs: np.ndarray = np.array([row['per_subject'][s] for s in subjects])
        gaps.append(abs(ours.mean() - theirs.mean()))
        p_values.append(float(ttest_rel(ours, theirs).pvalue))
        print(f'bilstm {key}: site {ours.mean():.4f}  script {theirs.mean():.4f}  paired t-test p = {p_values[-1]:.3f}')
    print(f'bilstm: largest gap {max(gaps) * 100:.2f} points, smallest p {min(p_values):.3f} over {len(reference)} sizes')


def main() -> None:
    compare_folds('motif_sync', 'kbestselector__k', 'fold_k')
    compare_bruteextratree()
    compare_itc()
    compare_bilstm()


if __name__ == '__main__':
    main()
