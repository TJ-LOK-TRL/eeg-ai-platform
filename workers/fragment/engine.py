"""
The Model Editor's engine tools. A model is the raw FragmentModel spec an
experiment's NNWrapper takes as its nn_model:

    FragmentModel:
      specs:   $specs
      hparams: {FragmentHParams: {}}
      init:    xavier_uniform                # optional
      blocks:
        - LayerBlock: {layer_cls: <Conv1d>, out_channels: 32, kernel_size: 3}
        - ...

It is checked like any spec (constructors, layer arguments, init), its blocks
traced on a dummy CPU input for the editor's data shape, then built as one
Chain, whose shape trace mirrors the spec's nesting (Chain, Parallel).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import yaml

from src.data.data_specs import DataSpecs
from src.experiments.yaml.model_loader import MODEL_CONTEXT_KEYS
from src.models.fragment import AutoBlock, Chain, StepInfo, inspect
from src.models.fragment.shape_trace import arch_context, block_plans, trace_blocks
from src.registry.object_builder import ObjectBuilder
from src.registry.object_checker import IssueCollector, ObjectChecker, is_class_spec, join_path, spec_shape

InShape = Tuple[int, ...]
YamlConfig = Union[str, Dict[str, Any]]
Context = Dict[str, Any]

FRAGMENT_MODEL: str = 'FragmentModel'


def _parse_yaml_config(yaml_config: YamlConfig) -> Dict[str, Any]:
    parsed: object = yaml_config if isinstance(yaml_config, dict) else yaml.safe_load(yaml_config)
    if not (is_class_spec(parsed) and next(iter(parsed)) == FRAGMENT_MODEL):
        raise ValueError(f'The model must be {{{FRAGMENT_MODEL}: {{specs, hparams, blocks}}}}, got {spec_shape(parsed)}.')
    return parsed


def _specs(context: Context) -> DataSpecs:
    return DataSpecs(
        n_channels=int(context['n_channels']),
        n_classes=int(context['n_classes']),
        n_times=int(context['n_times']),
        sfreq=float(context['sfreq']),
    )


def _blocks(spec: Dict[str, Any]) -> List[Any]:
    blocks: object = (spec[FRAGMENT_MODEL] or {}).get('blocks')
    return blocks if isinstance(blocks, list) else []


def _check(spec: Dict[str, Any], specs: DataSpecs) -> IssueCollector:
    """Every node against its constructor; then, if that passed, the blocks against the data shape."""
    issues: IssueCollector = IssueCollector()
    ObjectChecker(issues, context_keys=MODEL_CONTEXT_KEYS, expressions=True).check(spec, '')
    if not issues.has_errors:
        blocks_path: str = join_path(FRAGMENT_MODEL, 'blocks')
        # No class count to match: a group's blocks end wherever it is used.
        trace_blocks(block_plans(_blocks(spec), blocks_path), {'specs': specs, **arch_context(specs)},
                     (specs.n_channels, specs.n_times), None, issues, blocks_path)
    return issues


def _build_chain(yaml_config: YamlConfig, context: Context) -> Tuple[List[AutoBlock], Chain, InShape]:
    spec: Dict[str, Any] = _parse_yaml_config(yaml_config)
    specs: DataSpecs = _specs(context)
    _check(spec, specs).report().raise_if_errors('Invalid model')
    builder: ObjectBuilder = ObjectBuilder(context={'specs': specs, **arch_context(specs)})
    blocks: List[AutoBlock] = [builder.build(block) for block in _blocks(spec)]
    in_shape: InShape = (specs.n_channels, specs.n_times)
    return blocks, Chain(blocks, in_shape=in_shape), in_shape


def _step_info_to_dict(step: StepInfo) -> Dict[str, Any]:
    return {
        'name': step.name,
        'in_shape': list(step.in_shape),
        'out_shape': list(step.out_shape),
        'children': [_step_info_to_dict(child) for child in step.children],
    }


def validate(yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    try:
        blocks, chain, in_shape = _build_chain(yaml_config, context)
        out_shape: InShape = chain.out_shape(in_shape)
    except Exception as exc:
        return {'valid': False, 'error': str(exc)}
    return {
        'valid': True,
        'n_blocks': len(blocks),
        'in_shape': list(in_shape),
        'out_shape': list(out_shape),
    }


def shape_trace(yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    _, chain, in_shape = _build_chain(yaml_config, context)
    step: StepInfo = inspect(chain, in_shape)
    return {'trace': _step_info_to_dict(step)}


def build(yaml_config: YamlConfig, context: Context) -> Dict[str, Any]:
    blocks, chain, in_shape = _build_chain(yaml_config, context)
    out_shape: InShape = chain.out_shape(in_shape)
    n_params: int = sum(p.numel() for p in chain.parameters())
    return {
        'n_blocks': len(blocks),
        'in_shape': list(in_shape),
        'out_shape': list(out_shape),
        'n_params': n_params,
    }
