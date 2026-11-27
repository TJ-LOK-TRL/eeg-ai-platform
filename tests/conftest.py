from __future__ import annotations

import os

# Settings both images read at import (backend/core/config.py,
# workers/shared/config.py), pointed at nothing real: no test here talks to
# Redis, Postgres or a broker - they use fakes. Set before any test module
# imports the code under test; a real environment's values are not used.
os.environ['CELERY_BROKER_URL'] = 'redis://localhost:1/0'
os.environ['CELERY_RESULT_BACKEND'] = 'redis://localhost:1/1'
os.environ['DATABASE_URL'] = 'sqlite://'
os.environ['CORS_ORIGINS'] = '[]'
