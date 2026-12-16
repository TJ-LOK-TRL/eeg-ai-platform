from __future__ import annotations

import copy
import math
import random
import subprocess
import sys
import types
import weakref
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pytest
import torch

from src.experiments.experiment import model_input_specs
from src.experiments.yaml.loader import ExperimentYamlLoader
from src.registry.object_builder import ObjectBuilder
from workers.export.bundle import _imports, requirements
from workers.export.documents import requirements_txt
from workers.export.engine import export_experiment, folder_name
from workers.export.script import experiment_script
from workers.export.source import Imports, SpecError, SpecSource

# An experiment on the synthetic dataset (no data to download), using every spec form:
# classes, '$' variables, an expression, a reference, a split step and an evaluator param.
CONFIG: Dict[str, Any] = {
    'seed': 7,
    'dataset': {'DummySyntheticDataset': {}},
    'preprocessing': {
        'trials': {'epoching': {'EventEpoching': {}}},
        'split': [{'ZScoreNormalizer': {}}],
    },
    'evaluation': {'IntraSubjectFixedEvaluator': {'validation_ratio': 0.2, 'validation_split': {'RandomHoldout': {}}}},
    'model': {
        'NNWrapper': {
            'nn_model': {
                'FragmentModel': {
                    'specs': '$specs',
                    'hparams': {'FragmentHParams': {}},
                    'blocks': [
                        {'LayerBlock': {'layer_cls': '<Conv1d>', 'out_channels': 8, 'kernel_size': '=max(1, floor($sfreq * 0.02))'}},
                        {'Reduce': {'dim': -1, 'mode': 'mean'}},
                        {'LayerBlock': {'layer_cls': '<Linear>', 'out_features': '$n_classes'}},
                    ],
                },
            },
            'training': {'SingleRun': {'config': {'TrainerConfig': {'n_epochs': 1}}}},
        },
    },
}


# ── the objects built both ways ──────────────────────────────────────────────

def _differences(a: Any, b: Any, path: str, seen: Set[Tuple[int, int]], out: List[str]) -> None:
    """Where two object graphs differ: types (by module and name), values, tensors, attributes."""
    if (id(a), id(b)) in seen or len(out) > 3:
        return
    seen.add((id(a), id(b)))
    name = lambda t: (t.__module__, t.__qualname__)  # noqa: E731 - the engine makes a new class per built block
    if type(a) is not type(b) and name(type(a)) != name(type(b)):
        out.append(f'{path}: {type(a).__name__} != {type(b).__name__}')
    elif isinstance(a, weakref.ref):
        _differences(a(), b(), f'{path}()', seen, out)
    elif isinstance(a, torch.Tensor):
        if a.shape != b.shape or not torch.equal(a, b):
            out.append(f'{path}: tensors differ')
    elif isinstance(a, np.ndarray):
        if a.shape != b.shape or not np.array_equal(a, b):
            out.append(f'{path}: arrays differ')
    elif isinstance(a, type):
        if name(a) != name(b):
            out.append(f'{path}: {a} != {b}')
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f'{path}: {len(a)} items != {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(x, y, f'{path}[{i}]', seen, out)
    elif isinstance(a, dict):
        if path.endswith("hooks']"):     # torch numbers hooks from a global counter
            _differences(list(a.values()), list(b.values()), path, seen, out)
        elif list(a) != list(b):
            out.append(f'{path}: keys {list(a)} != {list(b)}')
        else:
            for key in a:
                _differences(a[key], b[key], f'{path}[{key!r}]', seen, out)
    elif isinstance(a, (types.FunctionType, types.MethodType, types.BuiltinFunctionType)) or not hasattr(a, '__dict__'):
        if not (a is b or a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))):
            out.append(f'{path}: {a!r} != {b!r}')
    else:
        _differences(vars(a), vars(b), f'{path}.__dict__', seen, out)


def _seeded(factory: Any, specs: Any) -> Any:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    return factory(specs)


def _built_by_main(source: str) -> Any:
    namespace: Dict[str, Any] = {'__name__': 'exported_main', '__file__': '/nowhere/main.py'}
    exec(compile(source, 'main.py', 'exec'), namespace)
    return namespace['build_experiment']()


def test_main_builds_what_the_loader_builds() -> None:
    script = experiment_script(copy.deepcopy(CONFIG), 'A test')
    assert script.source is not None, script.report.to_dict()
    mine = _built_by_main(script.source)
    theirs = ExperimentYamlLoader.load(copy.deepcopy(CONFIG))
    hooks = [cfg.params.pop('hooks') for cfg in mine.evaluations]
    for cfg in theirs.evaluations:            # EvaluationConfig.build builds each param when the run starts
        cfg.params = {key: ObjectBuilder().build(value) for key, value in cfg.params.items()}
    specs = model_input_specs(theirs.dataset, theirs.preprocessing)

    out: List[str] = []
    seen: Set[Tuple[int, int]] = set()
    for part in ('dataset', 'preprocessing', 'evaluations', 'seed'):
        _differences(getattr(mine, part), getattr(theirs, part), part, seen, out)
    _differences(_seeded(mine.model_factory, specs), _seeded(theirs.model_factory, specs), 'model', seen, out)
    assert out == []
    assert mine.seed == 7
    assert [type(h).__name__ for group in hooks for h in group] == ['PrintProgressHook']


def test_main_reads_like_the_config() -> None:
    source = experiment_script(copy.deepcopy(CONFIG), 'A test').source
    assert source is not None
    assert 'kernel_size=max(1, floor(specs.sfreq * 0.02))' in source
    assert 'from math import floor' in source
    assert 'layer_cls=nn.Conv1d' in source and 'from torch import nn' in source
    assert 'out_features=specs.n_classes' in source
    assert "'validation_split': RandomHoldout()" in source
    assert 'split=SplitPipeline([ZScoreNormalizer()])' in source
    compile(source, 'main.py', 'exec')


def test_a_class_the_run_would_not_find_refuses_the_export_at_its_path() -> None:
    config = copy.deepcopy(CONFIG)
    config['evaluation']['IntraSubjectFixedEvaluator']['validation_split'] = {'LastTrialsValidation': {}}
    script = experiment_script(config, 'A test')
    assert script.source is None
    [issue] = script.report.to_dict()['issues']
    assert issue['path'] == 'evaluation.IntraSubjectFixedEvaluator.validation_split.LastTrialsValidation'
    assert issue['severity'] == 'error'


def test_a_config_with_errors_is_not_exported() -> None:
    config = copy.deepcopy(CONFIG)
    config['dataset'] = {'NoSuchDataset': {}}
    result = export_experiment(config, 'A test')
    assert result['files'] is None
    assert any(issue['severity'] == 'error' for issue in result['report']['issues'])


# ── spec forms ───────────────────────────────────────────────────────────────

def test_each_spec_form_is_written_as_python() -> None:
    imports = Imports(set())
    write = SpecSource(imports, {'specs': 'specs', 'sfreq': 'specs.sfreq'}).write
    assert write('$specs', 'p').flat() == 'specs'
    assert write('=ceil($sfreq / 2) + abs(-1)', 'p').flat() == 'ceil(specs.sfreq / 2) + abs(-1)'
    assert write('<Linear>', 'p').flat() == 'nn.Linear'
    assert write({'plain': [1, 2.5, None, 'text']}, 'p').flat() == "{'plain': [1, 2.5, None, 'text']}"
    assert write({'FragmentHParams': None}, 'p').flat() == 'FragmentHParams()'
    others, project = imports.lines('src')
    assert others == ['from math import ceil', 'from torch import nn']
    assert project == ['from src.models.fragment.fragment_model import FragmentHParams']


def test_a_parameter_that_is_not_a_python_name_goes_in_a_mapping() -> None:
    code = SpecSource(Imports(set())).write({'FragmentHParams': {'lambda': 1, 'ok': 2}}, 'p')
    assert code.flat() == "FragmentHParams(ok=2, **{'lambda': 1})"


def test_what_the_builder_would_reject_is_reported_at_its_path() -> None:
    source = SpecSource(Imports(set()), {'specs': 'specs'})
    with pytest.raises(SpecError) as unknown:
        source.write({'blocks': [{'NoSuchBlock': {}}]}, 'model')
    assert unknown.value.path == 'model.blocks[0].NoSuchBlock' and unknown.value.code == 'unknown_class'
    with pytest.raises(SpecError) as variable:
        source.write('$n_classes', 'model.x')
    assert variable.value.path == 'model.x'


def test_a_long_call_is_broken_one_argument_per_line() -> None:
    code = SpecSource(Imports(set())).write({'FragmentHParams': {f'argument_{i}': 'x' * 10 for i in range(6)}}, 'p')
    lines = code.render().splitlines()
    assert lines[0] == 'FragmentHParams(' and lines[-1] == ')' and len(lines) == 8


def test_folder_names_are_safe() -> None:
    assert folder_name('My experiment (v2)') == 'my-experiment-v2'
    assert folder_name('???') == 'experiment'


# ── the folder ───────────────────────────────────────────────────────────────

def test_imports_are_read_at_any_depth_and_relative_ones_resolved(tmp_path: Path) -> None:
    package = tmp_path / 'src' / 'pkg'
    package.mkdir(parents=True)
    module = package / 'mod.py'
    module.write_text('import numpy as np\nfrom . import sibling\nfrom ..other import thing\n'
                      'def f():\n    import sklearn.svm\n    from src.lazy import x\n'
                      'try:\n    import mamba_ssm\nexcept ModuleNotFoundError:\n    import scipy\n')
    scan = _imports(module, 'src.pkg.mod')
    assert {'src.pkg.sibling', 'src.other.thing', 'src.lazy.x'} <= scan.project
    assert scan.required == {'numpy', 'sklearn', 'scipy'}
    assert scan.optional == {'mamba_ssm'}


def test_requirements_name_the_distribution_and_leave_out_the_standard_library() -> None:
    # pywt: its wheel (PyWavelets) has no top_level.txt, so the name comes from its installed files
    lines, missing = requirements({'sklearn', 'numpy', 'pywt', 'json', 'no_such_package_here'}, {'torch', 'numpy'})
    assert [line.split('==')[0] for line in lines] == ['numpy', 'PyWavelets', 'scikit-learn', '# torch']
    assert lines[-1].endswith('(optional: the code runs without it)')
    assert missing == ['no_such_package_here']
    # a package not found is not left out: requirements.txt names it, to be installed by hand
    assert requirements_txt(lines, missing).splitlines()[-1] == '# no_such_package_here'


def test_the_exported_folder_runs_with_nothing_of_the_engine_but_its_lib(tmp_path: Path) -> None:
    result = export_experiment(copy.deepcopy(CONFIG), 'A test')     # it checks the folder builds on its own
    assert result['files'] is not None and result['folder'] == 'a-test'
    files: Dict[str, str] = result['files']
    assert {'main.py', 'experiment.yaml', 'requirements.txt', 'README.md', 'LICENSE'} <= set(files)
    assert 'lib/src/experiments/experiment.py' in files
    assert not any('quick_tests' in path or path.endswith('.env') for path in files)
    assert any(line.startswith('torch==') for line in files['requirements.txt'].splitlines())
    assert 'makes its data itself' in files['README.md']
    assert files['LICENSE'].startswith('MIT License')

    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    # A whole run (one epoch), where an editable install of the engine is not on the import system.
    isolated_run = ("import sys, runpy\n"
                    "sys.meta_path[:] = [f for f in sys.meta_path if 'editable' not in repr(f).lower()]\n"
                    "runpy.run_path('main.py', run_name='__main__')\n"
                    "assert all('/lib/src/' in (m.__file__ or '/lib/src/') for n, m in sys.modules.items()"
                    " if n.startswith('src.') and m is not None)\n")
    run = subprocess.run([sys.executable, '-I', '-c', isolated_run], cwd=tmp_path, capture_output=True, text=True,
                         timeout=600, env={'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path)})
    assert run.returncode == 0, run.stderr[-3000:]
    assert 'Accuracy' in run.stdout
