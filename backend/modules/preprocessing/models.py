from typing import Any, Dict, List

from sqlalchemy import JSON, Boolean
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.db import Base
from backend.modules.documents.models import DocumentMixin


class PreprocessingPipelineRecord(DocumentMixin, Base):
    """A preprocessing pipeline built in the Builder (a step graph)."""

    __tablename__ = 'preprocessing_models'

    nodes: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    edges: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    # True when the graph is rooted at the two fixed Global/Split anchors - a
    # complete, standalone pipeline. False means it is rooted at a single
    # generic Start instead (no anchors), meaning it is an open-ended
    # reusable step sequence safe to embed as a Group elsewhere, so it is
    # offered in this canvas's own palette instead of the Experiment one.
    is_complete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
