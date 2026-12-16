from typing import Any, Dict

from pydantic import BaseModel, Field


class ExportExperimentRequest(BaseModel):
    # Names the folder and heads main.py and README.md.
    title: str = Field(min_length=1, max_length=200)
    yaml_config: Dict[str, Any]
