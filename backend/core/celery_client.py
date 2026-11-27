from celery import Celery

from backend.core.config import settings
from common.celery_routing import TASK_ROUTES

celery_client: Celery = Celery(
    'eeg_site_backend',
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

# Routing decisions are made by the publisher (this client), not the
# consumer (workers/celery_app.py's own celery_app instance, a separate
# object entirely) - a task_routes rule set only over there is invisible
# here. TASK_ROUTES comes from common/, shared into both the backend and
# worker Docker images, so both sides read the exact same routing table.
celery_client.conf.task_routes = TASK_ROUTES
