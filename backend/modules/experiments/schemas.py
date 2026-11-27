from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict


class SaveExperimentRequest(BaseModel):
    name: str
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]


class ExperimentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    updated_at: datetime


class ExperimentDetail(ExperimentSummary):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
