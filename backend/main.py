import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, List

from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.core.background import every, supervise
from backend.core.config import settings
from backend.core.csrf import CsrfHeaderMiddleware
from backend.core.db import session_scope
from backend.core.errors import register_exception_handlers
from backend.modules.auth.dependencies import get_current_user
from backend.modules.auth.router import router as auth_router
from backend.modules.auth.service import AuthService
from backend.modules.benchmarks.router import router as benchmarks_router
from backend.modules.catalogs.router import router as catalogs_router
from backend.modules.datasets.router import router as datasets_router
from backend.modules.experiments.router import router as experiments_router
from backend.modules.exports.router import router as exports_router
from backend.modules.fragments.router import router as fragments_router
from backend.modules.preprocessing.router import router as preprocessing_router
from backend.modules.runs.events import RunEventConsumer
from backend.modules.runs.monitor import sweep_dead_runs
from backend.modules.runs.router import router as runs_router
from backend.modules.runs.router import ws_router as runs_ws_router
from backend.modules.tasks.router import router as tasks_router

logging.basicConfig(level=logging.INFO)

# Every router here requires a signed-in user - enforced once, when mounted,
# so a new endpoint can't accidentally ship public. (Endpoints still take
# CurrentUser themselves, to act on that user's behalf; FastAPI resolves it
# once per request.)
PROTECTED_ROUTERS: List[APIRouter] = [
    tasks_router,
    catalogs_router,
    fragments_router,
    preprocessing_router,
    experiments_router,
    exports_router,
    benchmarks_router,
    datasets_router,
    runs_router,
]


def _sweep_dead_runs() -> None:
    sweep_dead_runs()


def _purge_expired_sessions() -> None:
    with session_scope() as db:
        AuthService(db, settings).purge_expired_sessions()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # The schema is owned by Alembic (`alembic upgrade head`), not created here.
    jobs: List[asyncio.Task[None]] = [
        asyncio.create_task(supervise('run-events', RunEventConsumer(settings.celery_broker_url).run)),
        asyncio.create_task(supervise('run-monitor', lambda: every(settings.run_monitor_interval_seconds, _sweep_dead_runs))),
        asyncio.create_task(supervise('session-purge', lambda: every(settings.session_purge_interval_seconds, _purge_expired_sessions))),
    ]
    try:
        yield
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


def create_app() -> FastAPI:
    app: FastAPI = FastAPI(title='EEG Site API', lifespan=lifespan)

    # Added last = outermost, so even a CSRF rejection carries CORS headers.
    app.add_middleware(CsrfHeaderMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )
    register_exception_handlers(app)

    app.include_router(auth_router)
    app.include_router(runs_ws_router)
    for router in PROTECTED_ROUTERS:
        app.include_router(router, dependencies=[Depends(get_current_user)])

    @app.get('/health')
    def health() -> Dict[str, str]:
        return {'status': 'ok'}

    return app


app: FastAPI = create_app()
