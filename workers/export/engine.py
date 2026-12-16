"""
Exports an experiment config as a folder of plain Python that runs without the
site: main.py (see script.py), lib/ with the engine code it uses (see
bundle.py), and the files that say how to install, get the data and run it
(see documents.py). The folder is assembled on disk, checked to build with
nothing of the engine but its lib/, and returned as {path: text}; the backend
zips it.
"""
from __future__ import annotations

import importlib
import inspect
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from workers.export.bundle import (
    ExportError,
    check,
    engine_files,
    engine_root,
    provenance,
    requirements,
    resources,
    trace,
)
from workers.export.documents import dataset_notes, env_example, license_text, readme, requirements_txt
from workers.export.script import LIB_DIR, experiment_script

DEFAULT_FOLDER: str = 'experiment'


def folder_name(title: str) -> str:
    """'My experiment (v2)' -> 'my-experiment-v2'."""
    slug = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
    return slug or DEFAULT_FOLDER


def export_experiment(config: Dict[str, Any], title: str) -> Dict[str, Any]:
    """
    {'report': the engine's validation report, 'folder': a folder name, 'files': {path: text}}.
    files is None when the config has errors (they are in the report). Raises ExportError
    when the experiment cannot be built to see what it needs, or the folder would not build.
    """
    title = ' '.join(title.split()) or DEFAULT_FOLDER.capitalize()
    script = experiment_script(config, title)
    if script.source is None:
        return {'report': script.report.to_dict(), 'folder': None, 'files': None}

    root = engine_root()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / folder_name(title)
        lib = folder / LIB_DIR
        folder.mkdir()
        main = folder / 'main.py'
        main.write_text(script.source, encoding='utf-8')

        found = trace(main, root)
        if found.discovered:
            raise ExportError('Building the experiment scanned the whole engine (the class registry), '
                              'so what it needs cannot be told apart.')
        modules, imported = engine_files(found, root)
        copied = list(modules.values()) + resources(found, root, modules)
        for path in copied:
            target = lib / path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

        pinned, unknown = requirements(imported.required, imported.optional)
        dataset_class = _dataset_class(found.dataset['class'] or '')
        notes = dataset_notes(dataset_class, f'{LIB_DIR}/{_relative_file(dataset_class, root)}',
                              found.dataset['moabb'], list(found.env))
        texts: Dict[str, str] = {
            'experiment.yaml': yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            'requirements.txt': requirements_txt(pinned, unknown),
            'README.md': readme(title, notes, provenance(root, copied), _pinned_version(pinned, 'torch')),
            'LICENSE': license_text(),
        }
        if found.env:
            texts['.env.example'] = env_example(sorted(found.env))
        for name, text in texts.items():
            (folder / name).write_text(text, encoding='utf-8')

        check(main, found.env)
        files = {str(path.relative_to(folder)): path.read_text(encoding='utf-8')
                 for path in sorted(folder.rglob('*')) if path.is_file() and '__pycache__' not in path.parts}
    return {'report': script.report.to_dict(), 'folder': folder.name, 'files': files}


def _pinned_version(pinned: List[str], distribution: str) -> Optional[str]:
    return next((line.split('==')[1] for line in pinned if line.split('==')[0].lower() == distribution), None)


def _dataset_class(qualified: str) -> type:
    module, _, name = qualified.rpartition('.')
    return getattr(importlib.import_module(module), name)


def _relative_file(cls: type, root: Path) -> str:
    return str(Path(inspect.getfile(cls)).resolve().relative_to(root))
