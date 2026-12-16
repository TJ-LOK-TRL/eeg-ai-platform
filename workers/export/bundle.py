"""
What an exported experiment needs from the engine, found by building it.

main.py is built in a fresh interpreter (trace_imports.py, trace mode) and every
project module that loads is taken. The modules those import inside functions
(they load only when the run reaches them, e.g. during training) are added by
reading their imports, until nothing new appears. Their files go to lib/ as
they are, under the same paths, so the code is the engine's own.

The packages they import from outside the project and the standard library are
the requirements, pinned to the versions installed here. Files other than code
the engine reads are copied too: those opened while building, and
RESOURCES, read only once a run starts.

check() builds the exported folder the same way with nothing of the engine
but lib/, so a folder that would not even build is never handed out.
"""
from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple

PROJECT: str = 'src'
TRACE_SCRIPT: Path = Path(__file__).with_name('trace_imports.py')
TRACE_TIMEOUT_SECONDS: float = 300.0

# Import names whose distribution is named otherwise, for packages installed without any
# metadata that names their files (conda's, for one).
DISTRIBUTION_NAMES: Dict[str, str] = {
    'sklearn': 'scikit-learn',
    'yaml':    'PyYAML',
    'dotenv':  'python-dotenv',
    'cv2':     'opencv-python',
    'PIL':     'Pillow',
    'skimage': 'scikit-image',
}

# Read once a run starts, so no build opens them: module -> files under the engine root.
RESOURCES: Dict[str, Tuple[str, ...]] = {
    'src.training.cuda_graphs': ('configs/cuda_graphs_validated.yaml',),
}


class ExportError(Exception):
    """The experiment could not be built to find what it needs, or the exported folder does not build."""


@dataclass(frozen=True)
class BuildTrace:
    modules:    Dict[str, Optional[str]]   # project module -> its file (None: a namespace package)
    env:        Dict[str, str]             # dataset path variables asked for -> value (never written out)
    opened:     List[str]                  # files other than code opened under the root
    dataset:    Dict[str, Optional[str]]   # 'class', and 'moabb': the MOABB dataset it wraps
    discovered: bool                       # the class registry scanned the project


def engine_root() -> Path:
    """The directory holding the engine's src package."""
    import src
    return Path(src.__file__).resolve().parent.parent


def trace(main_path: Path, root: Path) -> BuildTrace:
    """Build main.py's experiment against the installed engine (root), and see what it took."""
    return _run('trace', main_path, [str(root)], {})


def check(main_path: Path, env: Mapping[str, str]) -> None:
    """Build main.py's experiment with only the lib/ beside it; ExportError if it does not build there."""
    found = _run('check', main_path, [], env)
    lib = (main_path.parent / 'lib').resolve()
    outside = sorted(name for name, file in found.modules.items()
                     if file is not None and lib not in Path(file).resolve().parents)
    if outside:
        raise ExportError(f'The exported folder loads engine modules from outside lib/: {", ".join(outside)}.')


def _run(mode: str, main_path: Path, extra: List[str], env: Mapping[str, str]) -> BuildTrace:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'trace.json'
        process = subprocess.run(
            [sys.executable, '-I', str(TRACE_SCRIPT), mode, str(main_path), str(out), *extra],
            cwd=main_path.parent,
            env={**os.environ, **env, 'CUDA_VISIBLE_DEVICES': ''},
            capture_output=True,
            text=True,
            timeout=TRACE_TIMEOUT_SECONDS,
        )
        if process.returncode != 0 or not out.exists():
            where = 'the exported folder' if mode == 'check' else 'the experiment'
            raise ExportError(f'Building {where} failed:\n{_last_lines(process.stderr)}')
        raw = json.loads(out.read_text())
    return BuildTrace(modules=raw['modules'], env=raw['env'], opened=raw['opened'],
                      dataset=raw['dataset'], discovered=raw['discovered'])


def _last_lines(text: str, n: int = 15) -> str:
    return '\n'.join(text.strip().splitlines()[-n:])


# ── engine files ─────────────────────────────────────────────────────────────

def module_file(root: Path, module: str) -> Optional[Path]:
    """The file of a project module under root (a package's __init__.py), or None if it is not a module."""
    base = root.joinpath(*module.split('.'))
    for candidate in (base.with_suffix('.py'), base / '__init__.py'):
        if candidate.is_file():
            return candidate
    return None


# A try whose handler catches one of these makes the imports in its body optional.
_IMPORT_ERRORS: Set[str] = {'ImportError', 'ModuleNotFoundError', 'Exception', 'BaseException'}


@dataclass(frozen=True)
class ImportScan:
    project:  Set[str]   # project modules (or names in them) imported, anywhere in the code
    required: Set[str]   # other top-level packages imported
    optional: Set[str]   # those imported only inside a try that carries on without them


def _catches_import_errors(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return any(isinstance(t, ast.Name) and t.id in _IMPORT_ERRORS for t in caught)


def _import_nodes(node: ast.AST, guarded: bool = False) -> Iterator[Tuple[ast.AST, bool]]:
    """Every import statement under node, with whether a try around it catches import errors."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node, guarded
        return
    if isinstance(node, ast.Try):
        body_guarded = guarded or any(_catches_import_errors(h) for h in node.handlers)
        for child in node.body:
            yield from _import_nodes(child, body_guarded)
        for child in [*node.handlers, *node.orelse, *node.finalbody]:
            yield from _import_nodes(child, guarded)
        return
    for child in ast.iter_child_nodes(node):
        yield from _import_nodes(child, guarded)


def _imports(path: Path, module: str) -> ImportScan:
    """What a file imports, at any depth of its code (inside functions too)."""
    package = module if path.name == '__init__.py' else module.rpartition('.')[0]
    scan = ImportScan(project=set(), required=set(), optional=set())
    for node, guarded in _import_nodes(ast.parse(path.read_text(encoding='utf-8'), filename=str(path))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            assert isinstance(node, ast.ImportFrom)
            if node.level:
                base = package
                for _ in range(node.level - 1):
                    base = base.rpartition('.')[0]
                base = f'{base}.{node.module}' if node.module else base
            else:
                base = node.module or ''
            names = [base] + [f'{base}.{alias.name}' for alias in node.names if alias.name != '*']
        for name in names:
            top = name.split('.')[0]
            if top == PROJECT:
                scan.project.add(name)
            elif top and top != '__future__':
                (scan.optional if guarded else scan.required).add(top)
    return scan


def engine_files(found: BuildTrace, root: Path) -> Tuple[Dict[str, Path], ImportScan]:
    """
    (module -> its file under root, to copy; what they import, together): the modules the build
    loaded, the project modules any of them imports anywhere in its code, and so on, with every
    package's __init__.py on the way. A package some file needs is not optional for the folder.
    """
    pending: List[str] = [name for name, file in found.modules.items() if file is not None]
    seen:    Set[str] = set()
    files:   Dict[str, Path] = {}
    total = ImportScan(project=set(), required=set(), optional=set())
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        path = module_file(root, module)
        if path is None:
            continue                     # 'from src.x import name': a name in a module, not a module
        files[module] = path
        parts = module.split('.')
        pending.extend('.'.join(parts[:i]) for i in range(1, len(parts)))
        scan = _imports(path, module)
        pending.extend(scan.project)
        total.project.update(scan.project)
        total.required.update(scan.required)
        total.optional.update(scan.optional)
    total.optional.difference_update(total.required)
    return dict(sorted(files.items())), total


def resources(found: BuildTrace, root: Path, modules: Iterable[str]) -> List[Path]:
    """Files other than code the engine reads: opened while building, or listed in RESOURCES."""
    # Package metadata (an .egg-info beside src/) is read by importlib.metadata, not by the code.
    paths = {Path(p) for p in found.opened
             if not any(part.endswith(('.egg-info', '.dist-info')) for part in Path(p).parts)}
    for module in modules:
        paths |= {root / relative for relative in RESOURCES.get(module, ())}
    return sorted(p for p in paths if p.is_file() and p.name != '.env')


# ── requirements ─────────────────────────────────────────────────────────────

def requirements(required: Iterable[str], optional: Iterable[str] = ()) -> Tuple[List[str], List[str]]:
    """
    (requirement lines, imported packages not installed here). The standard library is left
    out; each package is the distribution that installed it, pinned to the version installed
    here (a local build label such as +cu121 dropped). Optional packages that are installed
    here are written as comments, so they can be installed by hand when wanted.
    """
    pinned, missing = _pinned(required)
    extra, _ = _pinned(set(optional) - set(required))
    comments = [f'# {line}    (optional: the code runs without it)' for line in extra]
    return pinned + comments, missing


def _pinned(packages: Iterable[str]) -> Tuple[List[str], List[str]]:
    distributions = _distributions_by_package()
    pinned: Dict[str, str] = {}
    missing: List[str] = []
    for package in sorted(set(packages) - set(sys.stdlib_module_names)):
        names = distributions.get(package) or [DISTRIBUTION_NAMES.get(package, package)]
        for name in names:
            try:
                version = metadata.version(name)
            except metadata.PackageNotFoundError:
                missing.append(package)
                continue
            pinned[name.lower()] = f'{metadata.metadata(name)["Name"]}=={version.split("+")[0]}'
    return [pinned[key] for key in sorted(pinned)], missing


def _distributions_by_package() -> Dict[str, List[str]]:
    """
    Import name -> the distributions that install it. metadata.packages_distributions() on
    Python 3.10 reads only top_level.txt, which many wheels no longer have (PyWavelets, imported
    as pywt, for one); without it the names are read from the files the distribution
    installed, as Python 3.11 does.
    """
    found: Dict[str, List[str]] = {}
    for dist in metadata.distributions():
        name = dist.metadata['Name']
        if not name:
            continue
        for package in (dist.read_text('top_level.txt') or '').split() or _installed_packages(dist):
            names = found.setdefault(package, [])
            if name not in names:
                names.append(name)
    return found


def _installed_packages(dist: metadata.Distribution) -> Set[str]:
    """The top-level import names among the files dist installed (its RECORD)."""
    packages: Set[str] = set()
    for file in dist.files or ():
        top = file.parts[0] if len(file.parts) > 1 else inspect.getmodulename(str(file))
        if top and '.' not in top and top != '__pycache__':    # not its .dist-info, nor a file outside
            packages.add(top)
    return packages


# ── provenance ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Provenance:
    commit:   Optional[str]   # the engine commit checked out, None outside a git checkout
    modified: List[str]       # copied files that differ from that commit (paths under the root)


def provenance(root: Path, files: Iterable[Path]) -> Provenance:
    relative = [str(path.relative_to(root)) for path in files]
    try:
        commit = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, check=True, timeout=30).stdout.strip()
        status = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--', *relative],
                                capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return Provenance(commit=None, modified=[])
    modified = sorted(line[3:].strip() for line in status.splitlines() if line.strip())
    return Provenance(commit=commit, modified=modified)
