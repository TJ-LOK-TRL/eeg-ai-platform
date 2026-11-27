"""
Runs one experiment config of this folder directly in the engine (the site runs the
same raw spec through its run queue) and writes its per-subject results.

    python paper/experiments/motor_imagery/run_engine.py paper/experiments/motor_imagery/ifnet/config.yaml
    python paper/experiments/motor_imagery/run_engine.py <config> [--seed 43] [--block 0]   # a repetition (variants.py)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from motor_imagery.variants import repetition
from provenance import engine_commit
from src.experiments.yaml.loader import ExperimentYamlLoader

def main(config_path: Path, seed: Optional[int], block: Optional[int]) -> None:
    # JSON specs (a site run's) through json: PyYAML reads JSON's 1e-06 as a string.
    text: str = config_path.read_text()
    config: Dict[str, Any] = json.loads(text) if config_path.suffix == '.json' else yaml.safe_load(text)
    # A site run's spec already holds its repetition; a folder's config gets it here.
    config, suffix, _ = repetition(config, seed, block) if config_path.suffix != '.json' else (config, '', '')
    started: float = time.perf_counter()
    results = ExperimentYamlLoader.load(config).run()
    # A model folder's config.yaml, or a site run's spec saved in its results/.
    model_dir: Path = config_path.parent.parent if config_path.parent.name == 'results' else config_path.parent
    out: Path = model_dir / 'results' / f'engine_{config_path.stem}{suffix}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {'engine_commit': engine_commit(), 'seconds': time.perf_counter() - started, 'results': []}
    for result in results:
        result.compute_all_metrics()
        payload['results'].append(result.to_dict())
    out.write_text(json.dumps(payload, indent=2, default=str))
    for result in results:
        print(f'{model_dir.name}: {result.accuracy_mean:.4f} +- {result.accuracy_std:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--block', type=int)
    args = parser.parse_args()
    main(args.config, args.seed, args.block)
