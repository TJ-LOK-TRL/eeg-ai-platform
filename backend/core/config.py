from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config: SettingsConfigDict = SettingsConfigDict(env_file='.env', extra='ignore')

    # Infrastructure
    celery_broker_url: str
    celery_result_backend: str
    database_url: str
    cors_origins: List[str]

    # Auth
    # Whether anyone can create an account from the login page. Accounts can
    # always be created from the server with `python -m backend.cli`.
    allow_registration: bool = True
    session_ttl_days: int = 30
    session_cookie_name: str = 'eeg_session'
    # Only send the session cookie over HTTPS - must be true in any deployment
    # served over TLS; false only for plain-http local development.
    session_cookie_secure: bool = False

    # Background jobs
    run_monitor_interval_seconds: float = 30.0
    session_purge_interval_seconds: float = 3600.0

    # How long Celery keeps a task's result (its default, 1 day) - task
    # ownership records live exactly as long, see modules/tasks/service.py.
    task_result_ttl_seconds: int = 86_400

    # How long a request waits for a worker to validate a run config. It takes
    # well under a second on an idle worker; this only bounds a busy one.
    validation_timeout_seconds: float = 15.0

    # How long a request waits for a worker to export an experiment as Python.
    # It builds the experiment twice in fresh interpreters (torch, mne and
    # moabb imported each time): about 15 s on an idle worker.
    export_timeout_seconds: float = 120.0


settings: Settings = Settings()
