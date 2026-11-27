"""
Is the canvas NetTraST (canvas/nettrast_notebook.yaml) the notebook's network? Both built
with the notebook's sizes, the canvas one given the notebook one's weights layer by layer;
then, in eval mode, the logits for the same batch (bit for bit) and every gradient (bit for
bit, or how far apart), and the same initial-weight distributions (drawn by PyTorch's
defaults in both; two-sample Kolmogorov-Smirnov test per tensor over several builds).

    python paper/experiments/inner_speech/nettrast/canvas/verify_canvas.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from notebook_model import NotebookNetTraST  # noqa: E402
from src.data.data_specs import DataSpecs  # noqa: E402
from src.experiments.yaml.model_loader import ModelYamlLoader  # noqa: E402
from src.registry.auto_discovery_registry import AutoDiscoveryRegistry  # noqa: E402
from src.registry.object_checker import IssueCollector  # noqa: E402

AutoDiscoveryRegistry.discover()
torch.use_deterministic_algorithms(True)
SPECS = DataSpecs(n_channels=128, n_classes=4, n_times=1024, sfreq=1024.0)
SPEC = Path(__file__).parent / 'nettrast_notebook.yaml'
INIT_BUILDS, INIT_MAX_SAMPLES, INIT_MIN_P = 10, 20_000, 0.001


def canvas() -> torch.nn.Module:
    issues = IssueCollector()
    plan = ModelYamlLoader.interpret({'NNWrapper': {'nn_model': yaml.safe_load(SPEC.read_text())}}, issues)
    ModelYamlLoader.trace_shapes(plan, SPECS, issues)
    if not issues.report().ok:
        raise SystemExit(issues.report().format())
    return ModelYamlLoader.factory(plan)(SPECS).model


def notebook_in_canvas_order(net: torch.nn.Module) -> List[torch.nn.Module]:
    n = net.net
    return [n.batch_norm1, n.conv1, n.spatial_tra, n.conv2, n.temporal_tra, n.transformer, n.batch_norm3, n.fc1, n.fc2]


def main() -> None:
    torch.manual_seed(0)
    reference = NotebookNetTraST()
    built = canvas()
    canvas_tensors = list(built.parameters()) + list(built.buffers())
    # parameters() lists every parameter before any buffer, so order the reference the same way.
    ref_tensors = ([p for m in notebook_in_canvas_order(reference) for p in m.parameters()]
                   + [b for m in notebook_in_canvas_order(reference) for b in m.buffers()])
    shapes_match = [a.shape == b.shape for a, b in zip(ref_tensors, canvas_tensors)]
    print(f'tensors: notebook {len(ref_tensors)}, canvas {len(canvas_tensors)}, same shapes {sum(shapes_match)}/{len(shapes_match)}')
    if len(ref_tensors) != len(canvas_tensors) or not all(shapes_match):
        raise SystemExit('FAIL: the two networks do not hold the same tensors')
    with torch.no_grad():
        for a, b in zip(ref_tensors, canvas_tensors):
            b.copy_(a)

    x = torch.randn(16, 128, 1024)
    y = torch.randint(0, 4, (16,))
    reference.eval(), built.eval()
    out_ref, out_canvas = reference(x), built(x)
    same_out = torch.equal(out_ref, out_canvas)
    print(f'logits identical: {same_out} (max |diff| {(out_ref - out_canvas).abs().max().item():.3g})')
    torch.nn.functional.cross_entropy(out_ref, y).backward()
    torch.nn.functional.cross_entropy(out_canvas, y).backward()
    ref_params = [p for m in notebook_in_canvas_order(reference) for p in m.parameters()]
    names = [f'{type(m).__name__}.{n}' for m in notebook_in_canvas_order(reference) for n, _ in m.named_parameters()]
    grads = [torch.equal(a.grad, b.grad) for a, b in zip(ref_params, built.parameters())]
    relative = [((a.grad - b.grad).abs().max() / a.grad.abs().max().clamp_min(1e-30)).item() for a, b in zip(ref_params, built.parameters())]
    print(f'gradients identical: {sum(grads)}/{len(grads)}; the others differ by at most {max(relative):.2g} of their largest value')
    for name, same, rel in zip(names, grads, relative):
        if not same:
            print(f'  {name}: relative {rel:.2g}')

    # Initial weights: both drawn by PyTorch's defaults; the same distribution per tensor (KS over builds).
    from scipy.stats import ks_2samp
    pooled: List[List[List[torch.Tensor]]] = []
    for seed in range(INIT_BUILDS):
        torch.manual_seed(seed)
        ref_fresh = [p for m in notebook_in_canvas_order(NotebookNetTraST()) for p in m.parameters()]
        torch.manual_seed(10_000 + seed)
        canvas_fresh = list(canvas().parameters())
        for i, (a, b) in enumerate(zip(ref_fresh, canvas_fresh)):
            if len(pooled) <= i:
                pooled.append([[], []])
            pooled[i][0].append(a.detach().flatten())
            pooled[i][1].append(b.detach().flatten())
    rng = torch.Generator().manual_seed(0)
    differ: List[str] = []
    p_values: List[float] = []
    constants: int = 0
    for name, (a, b) in zip(names, pooled):
        a, b = torch.cat(a), torch.cat(b)
        if a.unique().numel() == 1 or b.unique().numel() == 1:
            constants += 1
            if not torch.equal(a.unique(), b.unique()):
                differ.append(f'{name}: constant on one side only')
            continue
        a = a[torch.randperm(a.numel(), generator=rng)[:INIT_MAX_SAMPLES]]
        b = b[torch.randperm(b.numel(), generator=rng)[:INIT_MAX_SAMPLES]]
        p_value = ks_2samp(a.numpy(), b.numpy()).pvalue
        p_values.append(float(p_value))
        if p_value < INIT_MIN_P:
            differ.append(f'{name}: KS p {p_value:.2g}')
    print(f'initial weights ({INIT_BUILDS} builds each): ' + ('same distributions' if not differ else 'DIFFERENT: ' + '; '.join(differ)))
    print(f'  {len(p_values)} Kolmogorov-Smirnov tests, smallest p {min(p_values):.3f}, '
          f'{sum(p < 0.05 for p in p_values)} below 0.05, {sum(p < INIT_MIN_P for p in p_values)} below {INIT_MIN_P:g}; '
          f'{constants} constant tensors compared by equality')
    sys.exit(0 if same_out and not differ else 1)


if __name__ == '__main__':
    main()
