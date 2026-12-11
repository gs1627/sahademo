import json
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:4173,"
    "http://127.0.0.1:4173"
)


class Settings(BaseSettings):
    APP_NAME: str = "SAHA Resource Hub"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = True

    DATABASE_URL: str = f"sqlite:///{(PROJECT_ROOT / 'saha.db').as_posix()}"

    STORAGE_DIR: Path = PROJECT_ROOT / "storage"
    ORIGINALS_DIR: Path = STORAGE_DIR / "originals"
    PROCESSED_DIR: Path = STORAGE_DIR / "processed"
    BACKUPS_DIR: Path = STORAGE_DIR / "backups"

    OLLAMA_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "mistral:latest"
    OLLAMA_TIMEOUT: int = 90

    CORS_ORIGINS: str = DEFAULT_CORS_ORIGINS
    FRONTEND_ORIGIN: str = ""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_cors_origins(self) -> list[str]:
        """Parse explicit CORS origins and disallow unsafe wildcard credential access."""
        raw = (self.CORS_ORIGINS or "").strip()
        candidates: list[str] = []

        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    candidates.extend(str(item) for item in parsed)
            except json.JSONDecodeError:
                candidates.extend(raw.split(","))
        elif raw:
            candidates.extend(raw.split(","))

        if self.FRONTEND_ORIGIN:
            candidates.extend(self.FRONTEND_ORIGIN.split(","))

        origins: list[str] = []
        seen: set[str] = set()
        for item in candidates:
            cleaned = item.strip().rstrip("/")
            if not cleaned or cleaned == "*":
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                origins.append(cleaned)

        return origins


settings = Settings()

for directory in [
    settings.STORAGE_DIR,
    settings.ORIGINALS_DIR,
    settings.PROCESSED_DIR,
    settings.BACKUPS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
