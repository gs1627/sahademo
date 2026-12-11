from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    APP_NAME: str = "SAHA Resource Hub"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'saha.db').as_posix()}"

    STORAGE_DIR: Path = PROJECT_ROOT / "storage"
    ORIGINALS_DIR: Path = STORAGE_DIR / "originals"
    PROCESSED_DIR: Path = STORAGE_DIR / "processed"
    BACKUPS_DIR: Path = STORAGE_DIR / "backups"

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

for directory in [
    settings.STORAGE_DIR,
    settings.ORIGINALS_DIR,
    settings.PROCESSED_DIR,
    settings.BACKUPS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
