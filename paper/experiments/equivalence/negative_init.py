"""
Negative control of the initial-weights test in verify.py: the ShallowConvNet canvas network
of the site experiment with its `init` keys removed (PyTorch's default initialisation)
must fail the Kolmogorov-Smirnov comparison with the reference.

    CUDA_VISIBLE_DEVICES= python paper/experiments/equivalence/negative_init.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from verify import DataSpecs, same_initialisation, zero_dropout  # noqa: E402

CASES: Path = Path(__file__).parent / 'cases.yaml'
CASE: str = 'ShallowConvNet, the canvas network of the site experiment'


def without_init(node: Any) -> Any:
    """The spec with every `init` key removed."""
    if isinstance(node, dict):
        return {k: without_init(v) for k, v in node.items() if k != 'init'}
    if isinstance(node, list):
        return [without_init(v) for v in node]
    return node


def main() -> None:
    case: dict = next(c for c in yaml.safe_load(CASES.read_text()) if c['name'] == CASE)
    specs = DataSpecs(**case['specs'])
    builder = zero_dropout(json.loads(Path(case['builder_from']).read_text())['model'])
    print(f'=== {CASE}, with its init keys')
    with_init: bool = same_initialisation(CASE, case['reference'], builder, specs, case.get('unfused', ''))
    print(f'=== {CASE}, without its init keys (PyTorch default)')
    default: bool = same_initialisation(CASE, case['reference'], without_init(builder), specs, case.get('unfused', ''))
    passed: bool = with_init and not default
    print(f'\nNEGATIVE CONTROL {"PASS (the test detects the default initialisation)" if passed else "FAIL"}')
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
