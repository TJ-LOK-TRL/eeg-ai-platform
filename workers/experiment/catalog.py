from __future__ import annotations

from typing import Any, Dict, FrozenSet, List

from src.models.classifiers.pipeline_classifier import PipelineClassifier
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from workers.shared.catalog_entries import CLASSIFIER_WRAPPERS, class_entries, hparams_entries
from workers.shared.introspection import generic_params

# PipelineClassifier's parameters the canvas draws as nodes and their values
# (the classifier, the steps before it, the grid); the rest are its options.
_PIPELINE_PARTS: FrozenSet[str] = frozenset({'classifier', 'steps', 'param_grid'})


def classical_catalog() -> Dict[str, Any]:
    """
    The parts of an experiment's classical model, written as the engine builds it:

        EncoderClassifierWrapper:
          encoder:    {CSPEncoder: {specs: $specs, hparams: {CSPHParams: {n_components: 6}}}}
          classifier:
            PipelineClassifier:
              classifier: {SVMClassifier: {C: 1.0}}
              steps:      [{StandardScaling: {}}, {KBestSelector: {k: 50}}]
              param_grid: {kbestselector__k: [5, 50], clf__C: [0.1, 1]}
              cv:         {StratifiedFolds: {n_splits: 5}}

    encoders: every registered encoder (params: its HParams fields, hparams: that
    class); steps: what PipelineClassifier.steps takes, feature steps and
    selectors; classifiers; search_splits: what its cv takes; pipeline: its own
    options, every constructor parameter but the parts drawn as nodes.
    """
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()
    pipeline: List[Dict[str, Any]] = [param for param in generic_params(PipelineClassifier) if param['name'] not in _PIPELINE_PARTS]
    return {
        'encoders': hparams_entries(registry, Category.ENCODER),
        'steps': class_entries(registry, Category.FEATURE_STEP) + class_entries(registry, Category.SELECTOR),
        'classifiers': class_entries(registry, Category.CLASSIFIER, exclude=CLASSIFIER_WRAPPERS),
        'search_splits': class_entries(registry, Category.SEARCH_SPLIT),
        'pipeline': pipeline,
    }
