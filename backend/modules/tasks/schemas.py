from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel


class TaskAccepted(BaseModel):
    task_id: str


# Catalog tasks resolve to a list (datasets) or a dict, analyses to a dict.
TaskResult = Union[Dict[str, Any], List[Dict[str, Any]], None]


class TaskStatus(BaseModel):
    task_id: str
    # Celery's state: PENDING / STARTED / SUCCESS / FAILURE / RETRY / REVOKED
    status: str
    result: TaskResult = None
    error: Optional[str] = None
    traceback: Optional[str] = None
