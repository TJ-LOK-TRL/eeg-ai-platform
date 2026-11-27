from sqlalchemy.orm import Session

from backend.modules.benchmarks.models import BenchmarkConfigRecord
from backend.modules.benchmarks.schemas import SaveBenchmarkRequest
from backend.modules.documents.service import DocumentService


class BenchmarkService(DocumentService[BenchmarkConfigRecord, SaveBenchmarkRequest]):
    def __init__(self, db: Session) -> None:
        super().__init__(db, BenchmarkConfigRecord, 'Benchmark')

    def _apply(self, document: BenchmarkConfigRecord, payload: SaveBenchmarkRequest) -> None:
        document.name = payload.name
        document.datasets = payload.datasets
        document.models = payload.models
        document.evaluation = payload.evaluation
        document.seeds = payload.seeds
        document.output_dir = payload.output_dir
        document.skip_errors = payload.skip_errors
        document.verbose = payload.verbose
        document.parallel = payload.parallel
