from typing import Annotated

from fastapi import APIRouter, Depends, Response

from backend.core.config import settings
from backend.modules.exports.schemas import ExportExperimentRequest
from backend.modules.exports.service import ExportedFolder, ExportService
from backend.modules.tasks.dependencies import TaskServiceDep

router: APIRouter = APIRouter(prefix='/api/exports', tags=['exports'])


def _exports(tasks: TaskServiceDep) -> ExportService:
    return ExportService(tasks, settings.export_timeout_seconds)


Exports = Annotated[ExportService, Depends(_exports)]


# Signed in like every route here, though nothing is stored: the export costs
# a worker some seconds, which only users may spend.
@router.post('/experiment', response_class=Response)
def export_experiment(req: ExportExperimentRequest, exports: Exports) -> Response:
    folder: ExportedFolder = exports.experiment(req)
    return Response(
        content=folder.content,
        media_type='application/zip',
        headers={'Content-Disposition': f'attachment; filename="{folder.filename}"'},
    )
