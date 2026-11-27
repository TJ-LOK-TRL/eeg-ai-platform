from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import ModuleType
from typing import Annotated, Any, Callable, Dict, Iterable, List, Optional, get_args, get_origin, get_type_hints

import src.models.fragment.blocks as blocks_pkg
from src.models.fragment.blocks.primitive import INIT_FUNCTIONS, REGULARIZER_KEYS, LayerBlock, RegularizerSpec
from src.models.fragment.core import AutoBlock, AutoBlockBase, Parallel
from src.registry.object_builder import resolve_reference
from src.models.fragment.fragment_model import FragmentModel
from src.utils.nn_inspector import ParamInfo, _is_input_dim_param, describe_all
from workers.shared.introspection import generic_params, param_to_dict, signature_params

# Classes structurally excluded even though they satisfy the AutoBlock protocol:
# AutoBlockBase is the mixin mechanism itself (not a placeable block), and
# LayerBlock is represented per-torch-layer below instead of as one generic entry.
_EXCLUDED_CLASSES: tuple = (AutoBlockBase, LayerBlock)


def _is_composite(cls: type) -> bool:
    """
    Whether the block wraps other blocks (InitScope, ...): its constructor takes
    an AutoBlock. The canvas draws composition itself - a group is a Chain, a
    group with its own init an InitScope, a fork a Parallel - so these are not
    palette blocks.
    """
    def takes_block(hint: Any) -> bool:
        return hint is AutoBlock or any(takes_block(arg) for arg in get_args(hint))

    try:
        hints: Dict[str, Any] = get_type_hints(cls.__init__)
    except Exception:  # noqa: BLE001 - unresolvable annotations: not a composite we can tell
        return False
    return any(takes_block(hint) for hint in hints.values())


def _discover_fragment_block_classes() -> Dict[str, type]:
    """
    Walk every module under src.models.fragment.blocks (including nested
    packages like blocks/ops) and collect every concrete class that
    structurally satisfies the AutoBlock protocol.

    Fully dynamic: adding a new block class anywhere under blocks/ makes it
    appear here automatically, no name list to maintain.
    """
    found: Dict[str, type] = {}
    prefix: str = blocks_pkg.__name__ + '.'
    for module_info in pkgutil.walk_packages(blocks_pkg.__path__, prefix=prefix):
        module: ModuleType = importlib.import_module(module_info.name)
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ != module.__name__:
                continue  # skip re-exported / imported names, only classes defined here
            if obj in _EXCLUDED_CLASSES:
                continue
            if not issubclass(obj, AutoBlock) or _is_composite(obj):
                continue
            found[name] = obj
    return found


def _fuse_options() -> List[str]:
    """
    The valid 'fuse' modes for Parallel come from its own Literal type hint in
    the engine, not a list maintained here - adding a new mode to that
    Literal is enough for it to show up in the Merge node's editor.
    """
    # core.py uses `from __future__ import annotations`, so
    # inspect.signature(Parallel).parameters['fuse'].annotation would just be
    # the unevaluated string 'Literal[...]'. get_type_hints resolves it back
    # into the real typing.Literal object so get_args works.
    fuse_hint: object = get_type_hints(Parallel.__init__).get('fuse')
    return list(get_args(fuse_hint)) if fuse_hint is not None else []


def _typed_params(function: Callable[..., Any], names: Iterable[str]) -> List[Dict[str, Any]]:
    """Catalog entries for some of a function's parameters, their annotations resolved to real types."""
    hints: Dict[str, Any] = get_type_hints(function)
    parameters: Dict[str, inspect.Parameter] = dict(inspect.signature(function).parameters)
    return signature_params(
        parameters[name].replace(annotation=hints.get(name, parameters[name].annotation)) for name in names
    )


def _layer_options() -> List[Dict[str, Any]]:
    """LayerBlock's own options (max_norm, init, regularizer): they act on the wrapped layer's weight."""
    names: List[str] = [
        name for name, param in inspect.signature(LayerBlock.__init__).parameters.items()
        if name not in ('self', 'layer_cls') and param.kind is not inspect.Parameter.VAR_KEYWORD
    ]
    return _typed_params(LayerBlock.__init__, names)


def _arch_options() -> List[Dict[str, Any]]:
    """The whole network's options next to its blocks (init): FragmentModel's keyword-only parameters but blocks."""
    names: List[str] = [
        name for name, param in inspect.signature(FragmentModel.__init__).parameters.items()
        if param.kind is inspect.Parameter.KEYWORD_ONLY and name != 'blocks'
    ]
    return _typed_params(FragmentModel.__init__, names)


def _init_functions() -> Dict[str, List[Dict[str, Any]]]:
    """Every torch.nn.init function an 'init' accepts, with its options (not the tensor, nor a generator)."""
    return {
        name: signature_params(
            param for param in inspect.signature(function).parameters.values() if param.name not in ('tensor', 'generator')
        )
        for name, function in sorted(INIT_FUNCTIONS.items())
    }


def _regularizer_params() -> List[Dict[str, Any]]:
    """What a LayerBlock regularizer takes: each penalty (l1, l2) as an optional strength."""
    # RegularizerSpec is Dict[str, float], annotated with the engine's own check.
    mapping: Any = get_args(RegularizerSpec)[0] if get_origin(RegularizerSpec) is Annotated else RegularizerSpec
    _, strength = get_args(mapping)
    return [
        param_to_dict(ParamInfo(name=key, type_hint=Optional[strength], default=None, required=False))
        for key in REGULARIZER_KEYS
    ]


def _has_weight(layer_cls: type) -> bool:
    """
    Whether the layer's constructor sets a 'weight', which LayerBlock's max_norm,
    init and regularizer act on. Read from the constructors' own attribute names, since building a
    layer needs its arguments: convs, linear, embeddings and the normalisation
    layers set one; activations, pooling and recurrent layers (weight_ih_l0, ...) don't.
    """
    return any(
        'weight' in klass.__dict__['__init__'].__code__.co_names
        for klass in layer_cls.__mro__
        if hasattr(klass.__dict__.get('__init__'), '__code__')
    )


def _layer_reference(layer_cls: type) -> str:
    """How a spec names the layer class: '<Conv1d>', or the full name if the short one is ambiguous."""
    try:
        if resolve_reference(layer_cls.__name__) is layer_cls:
            return f'<{layer_cls.__name__}>'
    except TypeError:
        pass
    return f'<{layer_cls.__module__}.{layer_cls.__qualname__}>'


def block_catalog() -> Dict[str, Any]:
    """
    Palette entries {type, label, fixed, params}: type is the block class, and
    fixed the arguments that make the entry what it is, set once and never
    edited (a torch layer is a LayerBlock whose layer_cls is that layer).
    """
    layer_options: List[Dict[str, Any]] = _layer_options()
    torch_entries: List[Dict[str, Any]] = []
    for name, info in describe_all().items():
        params: List[Dict[str, Any]] = [
            param_to_dict(p) for p in info.params if not _is_input_dim_param(p.name)
        ]
        if _has_weight(info.cls):
            params += layer_options
        torch_entries.append({'type': 'LayerBlock', 'label': name, 'fixed': {'layer_cls': _layer_reference(info.cls)}, 'params': params})

    fragment_entries: List[Dict[str, Any]] = [
        {'type': name, 'label': name, 'fixed': {}, 'params': generic_params(cls)}
        for name, cls in sorted(_discover_fragment_block_classes().items())
    ]

    return {
        'torch_layers': sorted(torch_entries, key=lambda entry: str(entry['label'])),
        'fragment_blocks': fragment_entries,
        'fuse_options': _fuse_options(),
        'arch_options': _arch_options(),
        'init_functions': _init_functions(),
        'regularizer': _regularizer_params(),
    }