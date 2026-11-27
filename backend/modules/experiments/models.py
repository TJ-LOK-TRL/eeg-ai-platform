from typing import Any, Dict, List

from sqlalchemy import JSON
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.db import Base
from backend.modules.documents.models import DocumentMixin


class ExperimentRecord(DocumentMixin, Base):
    """An experiment built in the Builder: dataset + preprocessing + model + evaluation + trainer."""

    __tablename__ = 'experiment_models'

    nodes: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    edges: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
