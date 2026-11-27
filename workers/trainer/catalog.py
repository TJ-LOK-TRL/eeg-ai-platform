from __future__ import annotations

import dataclasses
import inspect
import typing
from typing import Any, Dict, List, Optional, Tuple

from src.training.callbacks.registry import get_callback_class, list_callbacks
from src.training.optimizers import optimizer_signatures
from src.training.procedures import training_procedures
from src.training.schedulers import scheduler_signatures
from src.training.test_time import TestTimeAdaptation
from src.training.trainer_config import PARAM_GROUP_SELECTORS, ParamGroupOverride, TrainerConfig
from workers.shared.introspection import dataclass_params, generic_params, signature_params

# A parameter group can also override these two, on top of the optimizer's own
# kwargs (see src/training/optimizers.py param_group_options). None: the
# group keeps the trainer-wide value.
_GROUP_BASE_OPTIONS: Tuple[inspect.Parameter, ...] = (
    inspect.Parameter('lr', inspect.Parameter.KEYWORD_ONLY, annotation=Optional[float], default=None),
    inspect.Parameter('weight_decay', inspect.Parameter.KEYWORD_ONLY, annotation=Optional[float], default=None),
)

# What chooses a parameter group's parameters (one at least): a regex on their
# names, their number of dimensions, the class of the layer that holds them.
_GROUP_SELECTORS: Tuple[inspect.Parameter, ...] = tuple(
    inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=typing.get_type_hints(ParamGroupOverride)[name], default=None)
    for name in PARAM_GROUP_SELECTORS
)


def _callback_params(cls: type) -> List[Dict[str, Any]]:
    """A callback's options: its dataclass fields, or its constructor's parameters when it is a plain class."""
    return dataclass_params(cls) if dataclasses.is_dataclass(cls) else generic_params(cls)


def _subclasses(cls: type) -> List[type]:
    found: List[type] = []
    for sub in cls.__subclasses__():
        found += [sub, *_subclasses(sub)]
    return found


def trainer_catalog() -> Dict[str, Any]:
    """
    There is only one Trainer "class" - unlike blocks/datasets/evaluators,
    there's no family of subclasses to discover, just one config surface:
    every field TrainerConfig has, including the structured ones.

    'callbacks' is its own small catalog alongside the flat params: each
    registered Callback subclass is itself a dataclass, introspectable the
    same way. An experiment writes TrainerConfig raw, its callbacks a list of
    {class_name: {kwargs}}; the benchmark's trainer form keys them by their
    registered name (type) instead.

    'optimizers' / 'schedulers' give, per choice, the kwargs it accepts - what
    optimizer_kwargs / scheduler_kwargs can hold once that optimizer or
    scheduler is chosen - and 'param_group_options' what each entry of
    param_group_overrides can set for that optimizer, next to the
    'param_group_selectors' that choose its parameters.

    An NNWrapper trains by a procedure ('procedures': SingleRun, one run;
    RetrainOnValidation, two), whose TrainerConfig fields ('config_fields')
    are the trainer node's own config; and may adapt the trained network to
    the test trials ('test_time': BatchNormOnTest, ...).
    """
    callback_entries: List[Dict[str, Any]] = [
        {'type': name, 'label': get_callback_class(name).__name__, 'class_name': get_callback_class(name).__name__,
         'params': _callback_params(get_callback_class(name))}
        for name in sorted(list_callbacks())
    ]
    optimizers: Dict[str, Tuple[inspect.Parameter, ...]] = optimizer_signatures()
    return {
        'params': dataclass_params(TrainerConfig),
        'callbacks': callback_entries,
        'optimizers': {name: signature_params(params) for name, params in optimizers.items()},
        'schedulers': {name: signature_params(params) for name, params in scheduler_signatures().items()},
        'param_group_selectors': signature_params(_GROUP_SELECTORS),
        'param_group_options': {name: signature_params(_GROUP_BASE_OPTIONS + params) for name, params in optimizers.items()},
        'procedures': [
            {'type': name, 'label': name, 'config_fields': list(cls.CONFIG_FIELDS),
             'needs_validation': cls.NEEDS_VALIDATION,
             'params': dataclass_params(cls, exclude=frozenset(cls.CONFIG_FIELDS))}
            for name, cls in sorted(training_procedures().items())
        ],
        'test_time': [
            {'type': cls.__name__, 'label': cls.__name__, 'params': generic_params(cls)}
            for cls in sorted(_subclasses(TestTimeAdaptation), key=lambda c: c.__name__) if not inspect.isabstract(cls)
        ],
    }
