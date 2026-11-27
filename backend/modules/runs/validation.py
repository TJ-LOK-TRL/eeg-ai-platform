from typing import Any, Dict, List

from backend.core.errors import InvalidConfigError
from backend.modules.runs.kinds import spec_for
from backend.modules.runs.models import RunKind
from backend.modules.runs.schemas import ConfigIssue, ValidationReport
from backend.modules.tasks.service import TaskService


class RunConfigValidator:
    """
    Checks a run config with the engine, without running it. The engine lives
    in the workers' image, so each run kind's validation task does the
    checking (RunKindSpec.validate_task_name) and this waits for its answer.
    A config that names a class or function outside the engine and torch.nn is
    refused by the engine's own resolver, before anything is imported.
    """

    def __init__(self, tasks: TaskService, timeout_seconds: float) -> None:
        self._tasks: TaskService = tasks
        self._timeout_seconds: float = timeout_seconds

    def validate(self, kind: RunKind, yaml_config: Dict[str, Any]) -> ValidationReport:
        """Raises ServiceUnavailableError when no worker answers in time."""
        report: Any = self._tasks.call(spec_for(kind).validate_task_name, [yaml_config], self._timeout_seconds)
        return ValidationReport.model_validate(report)

    def require_valid(self, kind: RunKind, yaml_config: Dict[str, Any]) -> None:
        """Raises InvalidConfigError, listing every issue, if the config has errors."""
        report: ValidationReport = self.validate(kind, yaml_config)
        errors: List[ConfigIssue] = [issue for issue in report.issues if issue.severity == 'error']
        if errors:
            noun: str = 'error' if len(errors) == 1 else 'errors'
            raise InvalidConfigError(
                f'The configuration has {len(errors)} {noun}.',
                [issue.model_dump() for issue in report.issues],
            )
