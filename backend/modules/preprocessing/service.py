from sqlalchemy.orm import Session

from backend.modules.documents.service import DocumentService
from backend.modules.preprocessing.models import PreprocessingPipelineRecord
from backend.modules.preprocessing.schemas import SavePipelineRequest


class PipelineService(DocumentService[PreprocessingPipelineRecord, SavePipelineRequest]):
    def __init__(self, db: Session) -> None:
        super().__init__(db, PreprocessingPipelineRecord, 'Pipeline')

    def _apply(self, document: PreprocessingPipelineRecord, payload: SavePipelineRequest) -> None:
        document.name = payload.name
        document.nodes = payload.nodes
        document.edges = payload.edges
        document.is_complete = payload.is_complete
