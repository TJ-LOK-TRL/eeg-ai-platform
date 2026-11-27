"""Checks that this platform and the engine it imports work together, without data or a GPU:

1. the backend app loads;
2. every catalog the workers serve to the editor builds from the engine;
3. every experiment spec behind the paper validates in the engine: the motor imagery configs and
   the spec of every site run (motor_imagery/*/results/site_spec*.json,
   inner_speech/*/results/site/*_spec.json).

Run from the platform's root, after `cp .env.example .env` and `source paper/experiments/env.sh`:

    python paper/experiments/verify_release.py
"""
from __future__ import annotations

import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, List, Tuple

import yaml

HERE: Path = Path(__file__).resolve().parent
ROOT: Path = HERE.parent.parent
sys.path.insert(0, str(ROOT))

CATALOGS: Tuple[Tuple[str, str], ...] = (
    ('workers.datasets.catalog', 'dataset_catalog'),
    ('workers.preprocessing.catalog', 'preprocessing_catalog'),
    ('workers.evaluation.catalog', 'evaluation_catalog'),
    ('workers.experiment.catalog', 'classical_catalog'),
    ('workers.fragment.catalog', 'block_catalog'),
    ('workers.trainer.catalog', 'trainer_catalog'),
)


def check(name: str, run: Callable[[], str], failures: List[str]) -> None:
    """Runs one check and prints its outcome; a failure is recorded, never raised."""
    try:
        detail: str = run()
        print(f'ok    {name}{f"  ({detail})" if detail else ""}')
    except Exception:
        failures.append(name)
        print(f'FAIL  {name}\n{traceback.format_exc()}')


def load_app() -> str:
    from backend.main import app
    return f'{len(app.routes)} routes'


def build_catalog(module: str, function: str) -> Callable[[], str]:
    def run() -> str:
        catalog: Any = getattr(importlib.import_module(module), function)()
        return f'{len(catalog)} entries'
    return run


def specs() -> List[Path]:
    """The experiment specs behind the paper's numbers (earlier runs in before_*/ are not checked)."""
    return sorted([*HERE.glob('motor_imagery/*/config*.yaml'),
                   *HERE.glob('motor_imagery/*/results/site_spec*.json'),
                   *HERE.glob('inner_speech/*/results/site/*_spec.json')])


def validate_spec(path: Path) -> Callable[[], str]:
    def run() -> str:
        from src.experiments.yaml.loader import validate_experiment_config
        raw: Any = yaml.safe_load(path.read_text()) if path.suffix == '.yaml' else json.loads(path.read_text())
        report: Any = validate_experiment_config(raw)
        if not report.ok:
            raise ValueError('\n'.join(str(issue.to_dict()) for issue in report.errors))
        return f'{len(report.warnings)} warnings' if report.warnings else ''
    return run


def main() -> int:
    import src
    print(f'engine: {Path(src.__file__).resolve().parent.parent}')
    failures: List[str] = []
    check('backend app', load_app, failures)
    for module, function in CATALOGS:
        check(f'catalog {function}', build_catalog(module, function), failures)
    paths: List[Path] = specs()
    for path in paths:
        check(f'spec {path.relative_to(HERE)}', validate_spec(path), failures)
    total: int = 1 + len(CATALOGS) + len(paths)
    print(f'\n{len(failures)} failed of {total}' if failures else f'\nall {total} checks passed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
