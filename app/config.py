from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "ASR Chat"
    model_repo: str = "mlx-community/whisper-large-v3-turbo"
    host: str = "0.0.0.0"
    port: int = 8001
    log_level: str = "info"


settings = Settings()
