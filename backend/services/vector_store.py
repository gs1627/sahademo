from contextlib import contextmanager
from pathlib import Path
import threading

from qdrant_client import QdrantClient, models

from backend.config import settings

COLLECTION_NAME = "saha_resource_chunks"
VECTOR_DIMENSION = 384
VECTOR_DISTANCE = models.Distance.COSINE

_QDRANT_LOCK = threading.RLock()


def get_vector_db_path() -> Path:
    """Return the configured local Qdrant persistence directory."""
    return settings.STORAGE_DIR / "vector_db"


@contextmanager
def qdrant_session():
    """Open local Qdrant safely under a process lock and close on exit."""
    vector_db_path = get_vector_db_path()
    vector_db_path.mkdir(parents=True, exist_ok=True)

    _QDRANT_LOCK.acquire()
    client = None
    try:
        try:
            client = QdrantClient(path=str(vector_db_path))
        except Exception as exc:
            message = str(exc).lower()
            if "already accessed" in message or "lock" in message:
                raise RuntimeError(
                    "Vector database is currently locked by another process."
                ) from exc
            raise RuntimeError(f"Vector database connection failed: {exc}") from exc

        yield client
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        _QDRANT_LOCK.release()
