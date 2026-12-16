"""
Builds an exported main.py's experiment and model in a fresh interpreter, without
running it (no data read, nothing fitted, CPU), and writes as JSON what that took:

    modules     every project module loaded ('src' and 'src.*'), with its file
    env         the dataset path variables the datasets asked for (src.config.env), with values
    opened      files opened under the root while building (resources the code reads)
    dataset     the dataset's class, and the MOABB dataset it wraps, if any
    discovered  whether the class registry scanned the project (main.py imports what it
                uses, so it should not have)

Run with python -I, so nothing of the site and no PYTHONPATH is on the path:

    python -I trace_imports.py trace MAIN OUT ENGINE_ROOT   the engine where it is installed
    python -I trace_imports.py check MAIN OUT               only the lib/ next to MAIN

In check mode an editable install of the engine is taken off the import system
first, so a module missing from lib/ fails here as it would on another machine.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT = 'src'


def _without_editable_finders() -> None:
    """An editable install finds the engine's top-level subpackages even where lib/ lacks them."""
    sys.meta_path[:] = [finder for finder in sys.meta_path if 'editable' not in repr(finder).lower()]
    sys.path_hooks[:] = [hook for hook in sys.path_hooks if 'editable' not in repr(hook).lower()]
    sys.path[:] = [entry for entry in sys.path if '__editable__' not in entry]
    sys.path_importer_cache.clear()


def _record_opens(root: Path, opened: List[str]) -> None:
    def hook(event: str, args: Any) -> None:
        if event != 'open' or not args or not isinstance(args[0], (str, os.PathLike)):
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except (OSError, ValueError):
            return
        if path.suffix not in ('.py', '.pyc') and root in path.parents and str(path) not in opened:
            opened.append(str(path))
    sys.addaudithook(hook)


def _record_env(asked: Dict[str, str]) -> None:
    """Wraps src.config.env._get, which every DatasetPaths method reads its variable with."""
    env = sys.modules.get(f'{PROJECT}.config.env')
    if env is None or not hasattr(env, '_get'):
        return
    original = env._get

    def recording_get(key: str) -> Any:
        value = original(key)
        asked[key] = str(value)
        return value
    env._get = recording_get


def _dataset_info(dataset: Any) -> Dict[str, Optional[str]]:
    wrapped = [value for value in vars(dataset).values() if type(value).__module__.split('.')[0] == 'moabb']
    return {
        'class':  f'{type(dataset).__module__}.{type(dataset).__qualname__}',
        'moabb':  type(wrapped[0]).__name__ if wrapped else None,
    }


def main() -> None:
    mode, main_path, out_path = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    if mode == 'trace':
        root = Path(sys.argv[4]).resolve()
        sys.path.append(str(root))
    else:
        root = main_path.parent / 'lib'
        _without_editable_finders()

    opened: List[str] = []
    asked:  Dict[str, str] = {}
    _record_opens(root, opened)

    spec = importlib.util.spec_from_file_location('exported_main', main_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _record_env(asked)

    experiment = module.build_experiment()
    experiments = sys.modules[f'{PROJECT}.experiments.experiment']
    specs = experiments.model_input_specs(experiment.dataset, experiment.preprocessing)
    experiment.model_factory(specs)

    registry = sys.modules.get(f'{PROJECT}.registry.auto_discovery_registry')
    discovered = bool(registry is not None and getattr(registry.AutoDiscoveryRegistry, '_discovered', False))
    modules = {name: getattr(m, '__file__', None) for name, m in list(sys.modules.items())
               if m is not None and (name == PROJECT or name.startswith(PROJECT + '.'))}
    out_path.write_text(json.dumps({
        'modules':    modules,
        'env':        asked,
        'opened':     opened,
        'dataset':    _dataset_info(experiment.dataset),
        'discovered': discovered,
    }))


if __name__ == '__main__':
    main()
