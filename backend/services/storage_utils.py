from contextlib import contextmanager
import json
from pathlib import Path
import re
import threading
from uuid import uuid4

_RESOURCE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_LOCK_REGISTRY_GUARD = threading.Lock()
_RESOURCE_LOCKS: dict[str, threading.RLock] = {}


def validate_resource_id(resource_id: str) -> str:
    """Validate that a resource ID is safe for filesystem paths and queries."""
    if not isinstance(resource_id, str) or not _RESOURCE_ID_PATTERN.match(resource_id):
        raise ValueError("Invalid resource ID format.")
    return resource_id


def resolve_safe_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename strictly within base_dir to prevent path traversal."""
    if not filename or Path(filename).name != filename:
        raise ValueError("Invalid stored filename.")

    base_resolved = base_dir.resolve()
    target_resolved = (base_resolved / filename).resolve()

    if not target_resolved.is_relative_to(base_resolved) or target_resolved == base_resolved:
        raise ValueError("Resolved path escapes storage directory.")

    return target_resolved


@contextmanager
def resource_lock(resource_id: str):
    """Serialize mutating operations targeting the same resource ID."""
    validate_resource_id(resource_id)
    with _LOCK_REGISTRY_GUARD:
        lock = _RESOURCE_LOCKS.setdefault(resource_id, threading.RLock())

    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.parent / f".{path.name}.{uuid4().hex}.tmp"
    try:
        temp_path.write_text(content, encoding=encoding)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: dict, *, indent: int | None = 2) -> None:
    """Serialize JSON and write atomically."""
    serialized = json.dumps(payload, ensure_ascii=False, indent=indent)
    atomic_write_text(path, serialized, encoding="utf-8")


def read_json_file(path: Path) -> dict:
    """Read and validate a JSON object file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupted JSON file: {path.name}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Invalid JSON structure in {path.name}.")
    return data
