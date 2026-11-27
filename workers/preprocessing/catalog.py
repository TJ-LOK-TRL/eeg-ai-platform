from __future__ import annotations

from typing import Any, Dict, List

from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from workers.shared.introspection import generic_params

# Containers the engine builds from a pipeline's lists itself, not steps to place in one.
_CONTAINERS = frozenset({'PreprocessingPipeline', 'RecordingPipeline'})


def preprocessing_catalog() -> Dict[str, Any]:
    """
    Every step the engine's PreprocessingYamlLoader accepts, by where it can go
    (src/preprocessing/yaml/loader.py), all discovered through the registry:

        trials.on_recordings  recording steps (SelectChannels, ToMicrovolts, ...)
                              and preprocessors, on the continuous recordings
        trials.epoching       the one epoching step that cuts the trials
        trials.on_trials      preprocessors fitted once on every subject's trials
        split                 preprocessors and augmentations, on each split
    """
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()

    def entries(category: Category) -> List[Dict[str, Any]]:
        return [
            {'type': name, 'label': name, 'params': generic_params(registry.get(name, category))}
            for name in sorted(registry.list(category)) if name not in _CONTAINERS
        ]

    return {
        'recording_steps': entries(Category.RECORDING_STEP),
        'epochings': entries(Category.EPOCHING),
        'preprocessors': entries(Category.PREPROCESSOR),
        'augmentations': entries(Category.AUGMENTATION),
    }
