from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict


class SavePipelineRequest(BaseModel):
    name: str
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    is_complete: bool = False


class PipelineSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    updated_at: datetime
    is_complete: bool


class PipelineDetail(PipelineSummary):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
