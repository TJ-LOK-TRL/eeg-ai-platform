from typing import Any, Dict, List

from sqlalchemy import JSON, Boolean, false
from sqlalchemy.orm import Mapped, mapped_column

from backend.core.db import Base
from backend.modules.documents.models import DocumentMixin


class FragmentModelRecord(DocumentMixin, Base):
    """A model architecture built in the Model Editor (a fragment graph)."""

    __tablename__ = 'fragment_models'

    nodes: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    edges: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)
    context: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    # True when the graph ends in an explicit End block - a complete, standalone
    # architecture. False means it is open-ended (no End block) and safe to
    # embed as a reusable Group elsewhere, so it is offered in the palette.
    is_complete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
