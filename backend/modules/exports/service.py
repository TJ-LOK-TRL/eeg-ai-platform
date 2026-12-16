import io
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List

from backend.core.errors import InvalidConfigError
from backend.modules.exports.schemas import ExportExperimentRequest
from backend.modules.tasks.service import TaskService
from common.task_names import TaskName


@dataclass(frozen=True)
class ExportedFolder:
    filename: str   # e.g. 'my-experiment.zip'
    content:  bytes


class ExportService:
    """
    Exports a config as a folder of plain Python that runs without the site,
    zipped. The engine lives in the workers' image, so a worker writes the
    folder's files (workers/export) and this only zips them.
    """

    def __init__(self, tasks: TaskService, timeout_seconds: float) -> None:
        self._tasks: TaskService = tasks
        self._timeout_seconds: float = timeout_seconds

    def experiment(self, req: ExportExperimentRequest) -> ExportedFolder:
        """
        Raises InvalidConfigError, listing every issue, when the config has errors,
        and ServiceUnavailableError when no worker answers in time or the export fails.
        """
        result: Dict[str, Any] = self._tasks.call(TaskName.EXPORT_EXPERIMENT, [req.yaml_config, req.title], self._timeout_seconds)
        if result['files'] is None:
            issues: List[Dict[str, Any]] = result['report']['issues']
            errors: int = sum(1 for issue in issues if issue['severity'] == 'error')
            raise InvalidConfigError(f"The configuration has {errors} {'error' if errors == 1 else 'errors'}.", issues)
        return ExportedFolder(filename=f"{result['folder']}.zip", content=_zip(result['folder'], result['files']))


def _zip(folder: str, files: Dict[str, str]) -> bytes:
    """The files inside one top-level folder, so unzipping makes a single directory."""
    buffer: io.BytesIO = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            entry = zipfile.ZipInfo(f'{folder}/{path}', date_time=time.localtime()[:6])
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16    # rw-r--r--: writestr with a bare name gives rw-------
            archive.writestr(entry, files[path])
    return buffer.getvalue()
