from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class SaveBenchmarkRequest(BaseModel):
    name: str
    datasets: List[Dict[str, Any]]
    models: List[Dict[str, Any]]
    evaluation: Dict[str, Any]
    seeds: List[int]
    output_dir: str
    skip_errors: bool = True
    verbose: int = 1
    # {gpu_ids, cpu_workers}, or None for the old fully-sequential runner -
    # see BenchmarkConfigRecord.parallel / src/benchmark/parallel_config.py.
    parallel: Optional[Dict[str, Any]] = None


class BenchmarkSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    updated_at: datetime


class BenchmarkDetail(BenchmarkSummary):
    datasets: List[Dict[str, Any]]
    models: List[Dict[str, Any]]
    evaluation: Dict[str, Any]
    seeds: List[int]
    output_dir: str
    skip_errors: bool
    verbose: int
    parallel: Optional[Dict[str, Any]] = None
