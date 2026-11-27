from __future__ import annotations

from typing import Any, Dict, List

from src.evaluation.yaml.loader import RUNTIME_PARAMS
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from workers.shared.introspection import dataclass_params

# The evaluator's fields that the experiment fills at runtime (the engine's own
# list: model, X, y, ...) or that the worker owns (where results are saved, the
# run's hooks) - never a YAML param. Every other field, BaseEvaluator's own
# random_state and validation_split included, is one.
_NOT_PARAMS: frozenset = RUNTIME_PARAMS | {'save_dir', 'hooks'}


def evaluation_catalog() -> Dict[str, Any]:
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()

    entries: List[Dict[str, Any]] = [
        {'type': name, 'label': name, 'params': dataclass_params(registry.get(name, Category.EVALUATOR), exclude=_NOT_PARAMS)}
        for name in sorted(registry.list(Category.EVALUATOR))
    ]
    return {'evaluators': entries}
