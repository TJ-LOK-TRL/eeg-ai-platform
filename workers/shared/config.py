from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config: SettingsConfigDict = SettingsConfigDict(env_file='.env', extra='ignore')

    celery_broker_url: str
    celery_result_backend: str


settings: Settings = Settings()
