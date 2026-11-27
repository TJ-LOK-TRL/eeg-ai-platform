# EEG-AI platform

A web platform for EEG decoding experiments. Datasets, preprocessing, models and evaluation
protocols are composed in a visual editor; the editor compiles each experiment to an explicit
spec, and the [engine](https://github.com/TJ-LOK-TRL/eeg-ai-platform-engine) runs it. Every run keeps the spec
it ran and the engine version that ran it.

This is the version used in the paper *Experiências de Descodificação de EEG como
Especificações Explícitas: uma Plataforma Web e uma Auditoria de Dez Resultados Publicados*
(CIAWI 2026). Every number in the paper comes from a script or a site run in
[`paper/experiments/`](paper/experiments/README.md).

## Layout

    backend/            FastAPI app, database models, Alembic migrations
    workers/            Celery workers: catalogs, compiling, training and evaluation runs
    common/             code shared by the backend and the workers
    frontend/           React + TypeScript (Vite) visual editor
    paper/experiments/  the paper's scripts, configs and results

## Run locally

The engine and this repository side by side:

    git clone https://github.com/TJ-LOK-TRL/eeg-ai-platform-engine
    git clone https://github.com/TJ-LOK-TRL/eeg-ai-platform

With Docker (PostgreSQL, Redis, backend and workers), from `eeg-ai-platform/`:

    cp .env.example .env
    docker compose up --build

The frontend, from `frontend/`:

    npm install
    npx vite

Without Docker: install the engine (see its README) and `pip install -r requirements.txt` in the
same Python 3.10 environment, start PostgreSQL and Redis, then from this folder:

    alembic upgrade head
    uvicorn backend.main:app --port 8001
    celery -A workers.celery_app worker -Q celery --concurrency=2 -n main@%h
    celery -A workers.celery_app worker -Q training --pool=solo --prefetch-multiplier=1 -n training@%h

Accounts: `python -m backend.cli create-user <name>`.

## Tests

The platform's own tests, from this folder (the paper's checks are in
[`paper/experiments/`](paper/experiments/README.md)):

    python -m pytest

## License

MIT, see `LICENSE`.

## Citation

See `CITATION.cff`, or the DOI on Zenodo.
