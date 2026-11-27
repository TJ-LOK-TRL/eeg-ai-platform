# Build context is the parent directory of both repos (eeg-ai-platform-engine + eeg-ai-platform)
# so the editable install of the eeg-ai engine can reach its sibling repo.
#
# Multi-stage: the "base" stage installs the eeg-ai engine and Python
# dependencies once; "backend" and "worker" each extend it with only their
# own subdirectory, so the two runtime images share the same base layers
# (and the same common/ code) instead of duplicating the install step.

FROM python:3.10-slim AS base

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY eeg-ai-platform-engine /app/eeg-ai-platform-engine
COPY eeg-ai-platform/requirements.txt /app/requirements.txt
COPY eeg-ai-platform/common /app/common

RUN pip install --no-cache-dir -e /app/eeg-ai-platform-engine \
    && pip install --no-cache-dir -r /app/requirements.txt

ENV PYTHONPATH=/app

FROM base AS backend

COPY eeg-ai-platform/backend /app/backend
COPY eeg-ai-platform/alembic.ini /app/alembic.ini

# Bring the schema up to date, then serve.
CMD ["sh", "-c", "alembic upgrade head && uvicorn backend.main:app --host 0.0.0.0 --port 8000"]

FROM base AS worker

COPY eeg-ai-platform/workers /app/workers

CMD ["celery", "-A", "workers.celery_app", "worker", "--loglevel=info"]
