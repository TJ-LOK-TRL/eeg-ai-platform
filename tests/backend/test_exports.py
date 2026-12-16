from __future__ import annotations

import io
import zipfile
from typing import Any, Dict, List, Sequence

import pytest

from backend.core.errors import InvalidConfigError
from backend.modules.exports.schemas import ExportExperimentRequest
from backend.modules.exports.service import ExportService
from common.task_names import TaskName

ISSUE: Dict[str, Any] = {'path': 'dataset', 'message': 'Unknown dataset.', 'severity': 'error'}


class FakeTasks:
    """Answers the export task with a fixed result, and records what it was asked."""

    def __init__(self, result: Dict[str, Any]) -> None:
        self.result: Dict[str, Any] = result
        self.calls: List[tuple] = []

    def call(self, task_name: str, args: Sequence[Any], timeout_seconds: float) -> Any:
        self.calls.append((task_name, list(args), timeout_seconds))
        return self.result


def _request() -> ExportExperimentRequest:
    return ExportExperimentRequest(title='My experiment', yaml_config={'dataset': {}})


def test_the_folder_is_zipped_inside_one_directory() -> None:
    tasks = FakeTasks({'report': {'ok': True, 'issues': []}, 'folder': 'my-experiment',
                       'files': {'main.py': 'print(1)\n', 'lib/src/__init__.py': ''}})
    folder = ExportService(tasks, 120.0).experiment(_request())  # type: ignore[arg-type]
    assert folder.filename == 'my-experiment.zip'
    with zipfile.ZipFile(io.BytesIO(folder.content)) as archive:
        assert sorted(archive.namelist()) == ['my-experiment/lib/src/__init__.py', 'my-experiment/main.py']
        assert archive.read('my-experiment/main.py') == b'print(1)\n'
        assert {info.external_attr >> 16 for info in archive.infolist()} == {0o644}   # readable by all, as files usually are
    assert tasks.calls == [(TaskName.EXPORT_EXPERIMENT, [{'dataset': {}}, 'My experiment'], 120.0)]


def test_a_config_with_errors_is_refused_with_its_issues() -> None:
    tasks = FakeTasks({'report': {'ok': False, 'issues': [ISSUE]}, 'folder': None, 'files': None})
    with pytest.raises(InvalidConfigError) as refused:
        ExportService(tasks, 120.0).experiment(_request())  # type: ignore[arg-type]
    assert refused.value.issues == [ISSUE]
    assert refused.value.message == 'The configuration has 1 error.'
