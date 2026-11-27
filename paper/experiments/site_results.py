"""The results a site run stored: from site/stored_runs/ (exported from the site's database), or
from the database itself for a run that is not there."""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

STORED_RUNS: Path = Path(__file__).parent / 'site' / 'stored_runs'


def _database(query: str) -> str:
    return subprocess.run(['docker', 'exec', 'eeg-postgres', 'psql', '-U', 'eeg', '-d', 'eeg_site', '-At', '-c', query],
                          capture_output=True, text=True).stdout.strip()


def _stored(run_id: int) -> Optional[Dict[str, Any]]:
    stored: Path = STORED_RUNS / f'{int(run_id)}.json'
    return json.loads(stored.read_text()) if stored.exists() else None


def _timestamp(text: str) -> datetime:
    """A timestamp as the database exports it (its fractional seconds may have fewer than 6 digits)."""
    return datetime.fromisoformat(re.sub(r'\.(\d+)', lambda m: '.' + m.group(1).ljust(6, '0')[:6], text))


def site_results(run_id: int) -> Optional[Dict[str, Any]]:
    """The finished run's evaluation result (its first, for runs that store several); None until it is done."""
    stored: Optional[Dict[str, Any]] = _stored(run_id)
    if stored is not None:
        results: Any = stored['results']
    else:
        out: str = _database(f"select results::text from runs where id = {int(run_id)} and status = 'done'")
        if not out:
            return None
        results = json.loads(out)
    return results[0] if isinstance(results, list) else results


def site_run_seconds(run_id: int) -> Optional[float]:
    """How long the finished run took on its worker, from start to end (the wait in the queue left out)."""
    stored: Optional[Dict[str, Any]] = _stored(run_id)
    if stored is not None:
        return (_timestamp(stored['finished_at']) - _timestamp(stored['started_at'])).total_seconds()
    out: str = _database(f"select extract(epoch from finished_at - started_at) from runs where id = {int(run_id)} and status = 'done'")
    return float(out) if out else None
