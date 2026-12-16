from celery import Celery

from common.celery_routing import TASK_ROUTES
from workers.shared.config import settings

# Longer than any run takes (see broker_transport_options below).
RUN_VISIBILITY_TIMEOUT_SECONDS: int = 7 * 24 * 3600

celery_app: Celery = Celery(
    'eeg_site_workers',
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        'workers.fragment.tasks',
        'workers.datasets.tasks',
        'workers.preprocessing.tasks',
        'workers.evaluation.tasks',
        'workers.trainer.tasks',
        'workers.experiment.tasks',
        'workers.benchmark.tasks',
        'workers.export.tasks',
        # Not tasks - Celery signal handlers that report tracked runs'
        # lifecycle to the backend (see common/run_events.py).
        'workers.shared.run_lifecycle',
    ],
)

celery_app.conf.update(
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
    task_track_started=True,
    task_routes=TASK_ROUTES,
    # The training worker (--pool=solo) acknowledges a task only once it
    # has finished. Redis hands an unacknowledged task to a worker again
    # after visibility_timeout (1 hour by default), so a run longer than
    # that ran twice. It has to outlast the longest run.
    broker_transport_options={'visibility_timeout': RUN_VISIBILITY_TIMEOUT_SECONDS},
)
