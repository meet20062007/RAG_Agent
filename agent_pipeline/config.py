from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


class Settings(BaseSettings):
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    embedding_mode: str = Field(default="local", alias="EMBEDDING_MODE")

    email_delivery_mode: str = Field(default="outbox", alias="EMAIL_DELIVERY_MODE")
    default_email_sender: str = Field(
        default="phase-a-agent@example.com", alias="DEFAULT_EMAIL_SENDER"
    )
    smtp_host: str | None = Field(default=None, alias="SMTP_HOST")
    smtp_port: int = Field(default=587, alias="SMTP_PORT")
    smtp_username: str | None = Field(default=None, alias="SMTP_USERNAME")
    smtp_password: str | None = Field(default=None, alias="SMTP_PASSWORD")
    smtp_use_tls: bool = Field(default=True, alias="SMTP_USE_TLS")

    app_env: str = Field(default="development", alias="APP_ENV")
    knowledge_dir: Path = ROOT_DIR / "data" / "knowledge_base"
    outbox_dir: Path = ROOT_DIR / "outbox"
    upload_dir: Path = ROOT_DIR / "uploads"

    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.knowledge_dir.mkdir(parents=True, exist_ok=True)
    settings.outbox_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
