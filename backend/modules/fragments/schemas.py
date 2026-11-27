from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict


class FragmentContext(BaseModel):
    n_channels: int
    n_times: int
    n_classes: int
    sfreq: float


class FragmentToolRequest(BaseModel):
    """Input to the engine-side tools: shape trace, validate, build."""

    # The parsed {FragmentModel: {...}} spec.
    yaml_config: Dict[str, Any]
    context: FragmentContext


class SaveFragmentModelRequest(BaseModel):
    name: str
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    context: FragmentContext
    is_complete: bool = False


class FragmentModelSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    updated_at: datetime
    is_complete: bool


class FragmentModelDetail(FragmentModelSummary):
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    context: FragmentContext
