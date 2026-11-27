"""
Bit-for-bit check of the model builder: each architecture in cases.yaml is
rebuilt from fragment blocks - exactly the model section the site's Model
Editor produces - and compared with the engine's reference implementation of
the same network. A case's builder is either written out ('builder') or taken
from a site experiment's compiled spec ('builder_from': a path, relative to the
site's root, to a site_spec.json, whose model section is the saved canvas
network as the site ran it; for these the initial weights are also checked to
come from the same distributions, see same_initialisation). Each comparison
checks parameter count and every tensor's shape, then, with the reference's
weights copied in, the outputs (eval and train mode) and every gradient, all
with torch.equal on CPU.

Run from the site's root, on the CPU:

    source paper/experiments/env.sh
    CUDA_VISIBLE_DEVICES= python paper/experiments/equivalence/verify.py paper/experiments/equivalence/cases.yaml
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

from src.data.data_specs import DataSpecs
from src.experiments.yaml.model_loader import ModelYamlLoader
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry
from src.registry.object_checker import IssueCollector

AutoDiscoveryRegistry.discover()
torch.use_deterministic_algorithms(True)


def build(model_section: Dict[str, Any], specs: DataSpecs) -> torch.nn.Module:
    issues = IssueCollector()
    plan = ModelYamlLoader.interpret(model_section, issues)
    if plan is None or not issues.report().ok:
        raise SystemExit(f'invalid model section: {issues.report().format()}')
    ModelYamlLoader.trace_shapes(plan, specs, issues)
    if not issues.report().ok:
        raise SystemExit(f'shape trace failed: {issues.report().format()}')
    return ModelYamlLoader.factory(plan)(specs).model


# The paper's layer-by-layer forward, on the reference's own layers - for
# references whose forward fuses layers into one op for speed (same math,
# another floating-point order, so not bit-comparable with a block chain).
def _unfused_eegnet(arch: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    return arch.classifier(arch.block3(arch.block2(arch.block1(x))).flatten(1))


def _unfused_shallow(arch: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = arch.batch_norm(arch.spatial_conv(arch.temporal_conv(x))) ** 2
    x = arch.dropout(torch.log(torch.clamp(arch.pool(x), min=1e-6)))
    return arch.classifier(x.flatten(1))


def _unfused_ifnet(arch: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """IFNet band by band: its grouped spatial conv and joint batch norm on one band's slice of the
    input channels and of their rows at a time."""
    F_, C = arch.n_features, x.shape[1] // len(arch.temporal)
    summed = 0
    for b, (conv, bn) in enumerate(zip(arch.temporal, arch.temporal_bn)):
        rows = slice(b * F_, (b + 1) * F_)
        spatial = torch.nn.functional.conv1d(x[:, b * C:(b + 1) * C], arch.spatial.weight[rows])
        normed = torch.nn.functional.batch_norm(
            spatial, arch.spatial_bn.running_mean[rows], arch.spatial_bn.running_var[rows],
            arch.spatial_bn.weight[rows], arch.spatial_bn.bias[rows], arch.spatial_bn.training,
            arch.spatial_bn.momentum, arch.spatial_bn.eps)
        summed = summed + bn(conv(normed))
    out = arch.dropout(arch.pool(torch.nn.functional.gelu(summed)))
    return arch.classifier(out.flatten(1))


UNFUSED = {'eegnet': _unfused_eegnet, 'shallow': _unfused_shallow, 'ifnet': _unfused_ifnet}
# The band-by-band IFNet is the reference's own forward exactly (same ops, same order), so it
# must not differ at all; EEGNet's and ShallowConvNet's fused forwards differ in float order.
EXACT_UNFUSED = {'ifnet'}


def _ifnet_tensors(module: torch.nn.Module) -> List[Tuple[str, torch.Tensor]]:
    """The reference IFNet's tensors in the canvas network's order: per band, its rows of the
    grouped 1x1 conv and of the joint batch norm, then its temporal conv and batch norm."""
    arch, F_ = module._arch, module._arch.n_features
    out: List[Tuple[str, torch.Tensor]] = []
    for b in range(len(arch.temporal)):
        rows = slice(b * F_, (b + 1) * F_)
        out.append((f'spatial.weight[{b}]', arch.spatial.weight[rows]))
        for key in ('weight', 'bias', 'running_mean', 'running_var'):
            out.append((f'spatial_bn.{key}[{b}]', getattr(arch.spatial_bn, key)[rows]))
        out.append(('spatial_bn.num_batches_tracked', arch.spatial_bn.num_batches_tracked))
        out.append((f'temporal.{b}.weight', arch.temporal[b].weight))
        out += [(f'temporal_bn.{b}.{k}', v) for k, v in arch.temporal_bn[b].state_dict().items()]
    return out + [(f'classifier.{k}', v) for k, v in arch.classifier.state_dict().items()]


def _ifnet_grads(module: torch.nn.Module) -> List[torch.Tensor]:
    """The reference IFNet's parameter gradients in the canvas network's parameter order."""
    arch, F_ = module._arch, module._arch.n_features
    out: List[torch.Tensor] = []
    for b in range(len(arch.temporal)):
        rows = slice(b * F_, (b + 1) * F_)
        out += [arch.spatial.weight.grad[rows], arch.spatial_bn.weight.grad[rows], arch.spatial_bn.bias.grad[rows],
                arch.temporal[b].weight.grad, arch.temporal_bn[b].weight.grad, arch.temporal_bn[b].bias.grad]
    return out + [arch.classifier.weight.grad, arch.classifier.bias.grad]


# References whose tensors are laid out differently from the canvas network's.
REFERENCE_TENSORS = {'ifnet': _ifnet_tensors}
REFERENCE_GRADS = {'ifnet': _ifnet_grads}


def zero_dropout(section: Any) -> Any:
    """The same section with every Dropout (and an RNNBlock's dropout) at 0, so train mode is deterministic."""
    if isinstance(section, dict):
        if section.get('layer_cls') == '<Dropout>':
            return {**section, 'p': 0.0}
        if section.get('layer_cls') == '<RNNBlock>':
            return {**section, 'dropout': 0.0}
        return {k: zero_dropout(v) for k, v in section.items()}
    if isinstance(section, list):
        return [zero_dropout(v) for v in section]
    return section


def tensors(module: torch.nn.Module) -> List[Tuple[str, torch.Tensor]]:
    return list(module.state_dict().items())


INIT_BUILDS: int = 20
INIT_MAX_SAMPLES: int = 20000
INIT_MIN_P: float = 1e-3
STATS = ('running_mean', 'running_var', 'num_batches_tracked')


@dataclass
class InitTests:
    """What the initial-weight check tested: each Kolmogorov-Smirnov test's p-value, and the
    tensors that hold one value on both sides (zeros or ones), compared by equality."""
    p_values: List[float] = field(default_factory=list)
    constants: int = 0

    def add(self, other: 'InitTests') -> None:
        self.p_values += other.p_values
        self.constants += other.constants

    def summary(self) -> str:
        p: np.ndarray = np.array(self.p_values)
        return (f'{len(p)} Kolmogorov-Smirnov tests, smallest p {p.min():.3f}, {int((p < 0.05).sum())} below 0.05, '
                f'{int((p < INIT_MIN_P).sum())} below {INIT_MIN_P:g} (Bonferroni: at most {len(p) * INIT_MIN_P:.1%} '
                f'chance of any false alarm); {self.constants} constant tensors compared by equality')


def same_initialisation(name: str, ref_section: Dict[str, Any], frag_section: Dict[str, Any], specs: DataSpecs,
                        unfused: str) -> Tuple[bool, InitTests]:
    """
    Do the canvas network and the reference draw their initial weights from the same
    distributions? Each is built INIT_BUILDS times; for every weight tensor the values of all
    builds are compared with a two-sample Kolmogorov-Smirnov test (and a tensor that is all
    zeros on one side must be all zeros on the other). A tensor that holds one value on both
    sides is counted as compared by equality, not as a test.
    """
    from scipy.stats import ks_2samp
    pooled: Dict[str, List[List[np.ndarray]]] = {}
    for seed in range(INIT_BUILDS):
        torch.manual_seed(seed)
        ref = build(ref_section, specs)
        torch.manual_seed(10_000 + seed)
        frag = build(frag_section, specs)
        for (rk, rv), (fk, fv) in zip(REFERENCE_TENSORS.get(unfused, tensors)(ref), tensors(frag)):
            if fk.endswith(STATS):
                continue
            sides = pooled.setdefault(fk, [[], []])
            sides[0].append(rv.detach().flatten().numpy().copy())
            sides[1].append(fv.detach().flatten().numpy().copy())
    rng = np.random.default_rng(0)
    ok = True
    tests = InitTests()
    for key, (ref_values, frag_values) in pooled.items():
        r, f = np.concatenate(ref_values), np.concatenate(frag_values)
        constant: bool = np.unique(r).size == 1 and np.unique(f).size == 1
        if constant:
            tests.constants += 1
        if not r.any() or not f.any():
            same = not r.any() and not f.any()
            detail = 'all zeros' if same else 'zeros on one side only'
        else:
            r = rng.choice(r, INIT_MAX_SAMPLES, replace=False) if r.size > INIT_MAX_SAMPLES else r
            f = rng.choice(f, INIT_MAX_SAMPLES, replace=False) if f.size > INIT_MAX_SAMPLES else f
            p_value = ks_2samp(r, f).pvalue
            same = bool(p_value >= INIT_MIN_P) or bool(np.array_equal(np.unique(r), np.unique(f)) and np.unique(r).size == 1)
            detail = f'KS p {p_value:.2g}, std {r.std():.4g} vs {f.std():.4g}'
            if not constant:
                tests.p_values.append(float(p_value))
        if not same:
            print(f'  init differs: {key}: {detail}')
        ok &= same
    print(f'initial weights ({INIT_BUILDS} builds each): {"same distributions" if ok else "DIFFERENT"}; {tests.summary()}')
    return ok, tests


def compare(name: str, ref_section: Dict[str, Any], frag_section: Dict[str, Any], specs: DataSpecs, unfused: str = '', batch: int = 16) -> bool:
    torch.manual_seed(0)
    ref = build(ref_section, specs)
    frag = build(frag_section, specs)
    ref_t, frag_t = REFERENCE_TENSORS.get(unfused, tensors)(ref), tensors(frag)
    n_ref = sum(p.numel() for p in ref.parameters())  # the same either way
    n_frag = sum(p.numel() for p in frag.parameters())
    print(f'\n=== {name}  (C={specs.n_channels}, T={specs.n_times}, sfreq={specs.sfreq}, classes={specs.n_classes})')
    print(f'trainable params: reference {n_ref}  builder {n_frag}  {"OK" if n_ref == n_frag else "MISMATCH"}')
    ok = n_ref == n_frag and len(ref_t) == len(frag_t)
    for (rk, rv), (fk, fv) in zip(ref_t, frag_t):
        same = tuple(rv.shape) == tuple(fv.shape)
        ok &= same
        if not same:
            print(f'  shape mismatch: {rk} {tuple(rv.shape)}  vs  {fk} {tuple(fv.shape)}')
    if len(ref_t) != len(frag_t):
        print(f'  tensor count: reference {len(ref_t)}  builder {len(frag_t)}')
        print('   ref :', [k for k, _ in ref_t]); print('   frag:', [k for k, _ in frag_t])
    if not ok:
        return False
    with torch.no_grad():
        for (_, rv), (_, fv) in zip(ref_t, frag_t):
            fv.copy_(rv)

    X = np.random.default_rng(0).standard_normal((batch, specs.n_channels, specs.n_times)).astype(np.float32)
    x_ref, x_frag = ref.input_adapter.transform(X), frag.input_adapter.transform(X)
    ref_forward = (lambda x: UNFUSED[unfused](ref._arch, x)) if unfused else ref
    for mode in ('eval', 'train'):
        getattr(ref, mode)(); getattr(frag, mode)()
        if unfused:
            with torch.no_grad():
                gap = (ref(x_ref) - ref_forward(x_ref)).abs().max().item()
            print(f'{mode:5s} reference fused vs layer-by-layer: max |diff| {gap:.3e}')
            if unfused in EXACT_UNFUSED:
                ok &= gap == 0
        ref.zero_grad(); frag.zero_grad()
        out_r, out_f = ref_forward(x_ref), frag(x_frag)
        same = out_r.shape == out_f.shape and torch.equal(out_r, out_f)
        diff = (out_r - out_f).abs().max().item() if out_r.shape == out_f.shape else float('nan')
        line = f'{mode:5s} output {tuple(out_r.shape)}: {"bit-identical" if same else f"DIFFERENT (max |diff| {diff:.3e})"}'
        if mode == 'train':
            out_r.square().sum().backward(); out_f.square().sum().backward()
            ref_grads = REFERENCE_GRADS[unfused](ref) if unfused in REFERENCE_GRADS else [p.grad for p in ref.parameters()]
            frag_params = list(frag.parameters())
            ok &= len(ref_grads) == len(frag_params)
            grads = [torch.equal(a, b.grad) for a, b in zip(ref_grads, frag_params)]
            line += f'; gradients identical: {sum(grads)}/{len(grads)}'
            same &= all(grads)
        print(line)
        ok &= same
    return ok


if __name__ == '__main__':
    cases: List[Dict[str, Any]] = yaml.safe_load(open(sys.argv[1]))
    results: Dict[str, bool] = {}
    init_tests = InitTests()
    init_networks: int = 0
    for case in cases:
        specs = DataSpecs(**case['specs'])
        builder = zero_dropout(json.loads(Path(case['builder_from']).read_text())['model']) if 'builder_from' in case else case['builder']
        results[case['name']] = compare(case['name'], case['reference'], builder, specs, case.get('unfused', ''))
        if 'builder_from' in case:
            same, tests = same_initialisation(case['name'], case['reference'], builder, specs, case.get('unfused', ''))
            results[case['name']] &= same
            init_tests.add(tests)
            init_networks += 1
    print('\nSUMMARY', {k: 'PASS' if v else 'FAIL' for k, v in results.items()})
    print(f'INITIAL WEIGHTS of the {init_networks} canvas networks of the site experiments: {init_tests.summary()}')
    sys.exit(0 if all(results.values()) else 1)
