from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional

from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from workers.shared.introspection import dataclass_params, generic_params

# Catalog entries ({type, label, params}) for registry categories, shared by
# every catalog that lists engine classes this way (the classical one, for now).


def hparams_entries(registry: AutoDiscoveryRegistry, category: Category) -> List[Dict[str, Any]]:
    """
    Classes configured through an HParams dataclass (encoders, NN models):
    their __init__ only takes specs/hparams, neither user-facing, so the
    params are the HParams fields, and hparams names that class - a raw spec
    writes them as {Class: {specs: $specs, hparams: {HParamsClass: params}}}.
    """
    entries: List[Dict[str, Any]] = []
    for name in sorted(registry.list(category)):
        hparams_cls = registry.get_hparams(name)
        params: List[Dict[str, Any]] = dataclass_params(hparams_cls) if hparams_cls is not None else []
        hparams: Optional[str] = hparams_cls.__name__ if hparams_cls is not None else None
        entries.append({'type': name, 'label': name, 'hparams': hparams, 'params': params})
    return entries


def class_entries(registry: AutoDiscoveryRegistry, category: Category, exclude: FrozenSet[str] = frozenset()) -> List[Dict[str, Any]]:
    """Classes configured through their own constructor (classifiers, selectors)."""
    return [
        {'type': name, 'label': name, 'params': generic_params(registry.get(name, category))}
        for name in sorted(registry.list(category))
        if name not in exclude
    ]


# PipelineClassifier wraps the picked classifier with its steps and grid -
# the canvas draws it as that chain of nodes, never as a choice of its own.
CLASSIFIER_WRAPPERS: FrozenSet[str] = frozenset({'PipelineClassifier'})
