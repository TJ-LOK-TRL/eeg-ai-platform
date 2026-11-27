from __future__ import annotations

import dataclasses
import inspect
import typing
from typing import Any, Dict, FrozenSet, Iterable, List

from src.utils.nn_inspector import ParamInfo

# Generic constructor-param introspection, shared by every catalog
# (fragment blocks, preprocessing steps, evaluators, ...) that has no
# hand-curated metadata of its own to fall back on.


def stringify_type_hint(hint: object) -> str:
    if hint is inspect.Parameter.empty:
        return 'Any'
    # isinstance(hint, type) is True not just for plain classes (float, int,
    # a custom class) but also, surprisingly, for PEP 585 generic aliases
    # like collections.abc.Sequence[Literal['eeg', 'eog']] (a types.GenericAlias)
    # - without the get_origin() guard, the branch below would take the
    # .__name__ shortcut for those too and silently drop everything inside
    # the brackets (Sequence[Literal[...]] -> just 'Sequence'), which is
    # exactly the information a frontend param editor needs to know this is
    # a fixed enum, not a free-form list.
    if isinstance(hint, type) and typing.get_origin(hint) is None:
        return hint.__name__
    return str(hint)


def json_safe_default(value: object) -> object:
    if value is inspect.Parameter.empty:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe_default(v) for v in value]
    if isinstance(value, dict):
        return {str(key): json_safe_default(v) for key, v in value.items()}
    # an object default (e.g. an evaluator's validation_split) as the spec that builds it
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {type(value).__name__: {f.name: json_safe_default(getattr(value, f.name)) for f in dataclasses.fields(value) if f.init}}
    return str(value)


def param_to_dict(param: ParamInfo) -> Dict[str, Any]:
    return {
        'name': param.name,
        'required': param.required,
        'default': json_safe_default(param.default),
        'type_hint': stringify_type_hint(param.type_hint),
    }


def signature_params(parameters: Iterable[inspect.Parameter]) -> List[Dict[str, Any]]:
    """Catalog entries for a list of signature parameters (no self, no *args/**kwargs)."""
    return [
        param_to_dict(ParamInfo(
            name=param.name,
            type_hint=param.annotation,
            default=param.default,
            required=param.default is inspect.Parameter.empty,
        ))
        for param in parameters
        if param.name != 'self' and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


def generic_params(cls: type) -> List[Dict[str, Any]]:
    try:
        sig: inspect.Signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return []
    return signature_params(sig.parameters.values())


def dataclass_params(cls: type, exclude: FrozenSet[str] = frozenset()) -> List[Dict[str, Any]]:
    """
    Field-level introspection for a @dataclass, as an alternative to
    generic_params() when the class has no meaningful __init__ signature of
    its own (dataclasses generate one, but exclude is what lets callers
    strip out fields that are runtime wiring rather than real YAML params -
    see evaluation/catalog.py's BaseEvaluator fields for the motivating case).
    """
    result: List[Dict[str, Any]] = []
    for field in dataclasses.fields(cls):
        if field.name in exclude:
            continue
        # field(init=False, ...) fields (e.g. a callback's internal
        # _best_value/best_state tracking) aren't accepted by the
        # constructor at all - reporting them as editable params would let
        # the frontend send them straight back as kwargs and crash
        # cls(**kwargs) with an unexpected-keyword-argument TypeError.
        if not field.init:
            continue
        has_default = field.default is not dataclasses.MISSING
        has_factory = field.default_factory is not dataclasses.MISSING  # type: ignore[misc]
        default = field.default if has_default else (field.default_factory() if has_factory else None)  # type: ignore[misc]
        result.append({
            'name': field.name,
            'required': not (has_default or has_factory),
            'default': json_safe_default(default),
            'type_hint': stringify_type_hint(field.type),
        })
    return result
