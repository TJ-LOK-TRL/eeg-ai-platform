from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

from src.datasets.core.base_dataset import BaseDataset
# The dataset params that only shape get_data(), and where their work goes in an experiment
# (the engine's own table; it reads the recordings, so these are errors there).
from src.experiments.yaml.loader import TRIAL_PARAMS as GET_DATA_PARAMS
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry, Category
from workers.shared.introspection import generic_params


def dataset_catalog() -> List[Dict[str, Any]]:
    """
    Every dataset class the engine knows about, discovered the same way as
    every other catalog: a new BaseDataset subclass appears here on its own.

    Everything comes from the class's own constants (paradigm, subjects,
    sessions, channels, classes, native sampling rate) - the same ones the
    engine validates a config against, so a picker built from them never
    offers a value the engine would reject. 'params' is the constructor's
    signature, introspected like every other catalog, without the params
    that only shape get_data(): an experiment reads the recordings, so their
    work is done by its preprocessing ('moved_params' says by what).
    """
    registry: AutoDiscoveryRegistry = AutoDiscoveryRegistry()
    registry.discover()

    entries: List[Dict[str, Any]] = []
    for name in registry.list(Category.DATASET):
        cls: Type[BaseDataset] = registry.get_dataset_class(name)
        subjects: Optional[Tuple[int, ...]] = cls.SUBJECTS
        entries.append({
            'name': name,
            'paradigm': cls.PARADIGM.value,
            'subjects': list(subjects) if subjects is not None else None,
            'sessions': list(cls.SESSIONS),
            'channels': {ch_type: len(names) for ch_type, names in cls.CHANNELS.items()},
            'classes': list(cls.CLASSES),
            'sfreq': cls.NATIVE_SFREQ,
            'params': [param for param in generic_params(cls) if param['name'] not in GET_DATA_PARAMS],
            'moved_params': {name: GET_DATA_PARAMS[name] for name in sorted(GET_DATA_PARAMS)},
        })
    return sorted(entries, key=lambda entry: str(entry['name']))
