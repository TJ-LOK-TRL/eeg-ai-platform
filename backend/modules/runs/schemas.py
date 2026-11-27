from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field

from backend.modules.runs.models import RunKind


# An experiment's canvas graph, as an experiment saves it.
class RunGraph(BaseModel):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]


# yaml_config is always the parsed config, never a string: the engine's
# loaders read a string as a path on the worker's filesystem.
class StartExperimentRun(BaseModel):
    kind: Literal['experiment']
    name: str = Field(default='Untitled', max_length=200)
    yaml_config: Dict[str, Any]
    # The saved experiment it was launched from, if any.
    experiment_id: Optional[int] = None
    # The canvas graph yaml_config was compiled from, kept with the run so the
    # run's own version can be opened again.
    graph: Optional[RunGraph] = None


class StartBenchmarkRun(BaseModel):
    kind: Literal['benchmark']
    name: str = Field(default='Untitled', max_length=200)
    yaml_config: Dict[str, Any]
    # The saved benchmark config it was launched from, if any.
    benchmark_id: Optional[int] = None


# Discriminated by `kind` (see the router's Body(discriminator=...)).
StartRunRequest = Union[StartExperimentRun, StartBenchmarkRun]


class ValidateRunConfig(BaseModel):
    kind: RunKind
    yaml_config: Dict[str, Any]


# The engine's ValidationReport.to_dict() (see workers/*/engine.py).
class ConfigIssue(BaseModel):
    # Where in the config, e.g. 'dataset.BCICompIV2a.subjects[1]'; '' for the whole config.
    path: str
    message: str
    severity: Literal['error', 'warning']
    # A stable id: missing_section, unknown_class, invalid_value, ...
    code: str


class ValidationReport(BaseModel):
    # True when no issue is an error - warnings never block a run.
    ok: bool
    issues: List[ConfigIssue]


class RunStarted(BaseModel):
    run_id: int
    task_id: str


class RunSummary(BaseModel):
    id: int
    task_id: str
    kind: RunKind
    name: str
    status: str
    experiment_id: Optional[int]
    benchmark_id: Optional[int]
    error_message: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
    accuracy_summary: Optional[str]
    # Whether the run kept what it ran (runs started before that was kept did not).
    has_config: bool


class RunDetail(RunSummary):
    results: Optional[List[Dict[str, Any]]]


# What a run ran: the spec the worker received and, for an experiment, the canvas graph it came from.
class RunConfig(BaseModel):
    id: int
    kind: RunKind
    name: str
    yaml_config: Dict[str, Any]
    graph: Optional[RunGraph]
