"""Where a result comes from: the engine's checked-out commit, written next to every number."""
from __future__ import annotations

import subprocess
from pathlib import Path

import src

ENGINE: Path = Path(src.__file__).resolve().parent.parent


def engine_commit() -> str:
    """The engine's checked-out commit, with '+dirty' when it has uncommitted changes."""
    run = lambda *args: subprocess.run(['git', '-C', str(ENGINE), *args], capture_output=True, text=True).stdout.strip()
    return run('rev-parse', 'HEAD') + ('+dirty' if run('status', '--porcelain', '--untracked-files=no') else '')
