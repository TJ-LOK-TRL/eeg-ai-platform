from sqlalchemy.orm import Session

from backend.modules.documents.service import DocumentService
from backend.modules.experiments.models import ExperimentRecord
from backend.modules.experiments.schemas import SaveExperimentRequest


class ExperimentService(DocumentService[ExperimentRecord, SaveExperimentRequest]):
    def __init__(self, db: Session) -> None:
        super().__init__(db, ExperimentRecord, 'Experiment')

    def _apply(self, document: ExperimentRecord, payload: SaveExperimentRequest) -> None:
        document.name = payload.name
        document.nodes = payload.nodes
        document.edges = payload.edges
