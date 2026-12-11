from functools import lru_cache
import json
import math
from pathlib import Path
import threading

from fastembed import TextEmbedding

from backend.services.storage_utils import atomic_write_json

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSION = 384
MARKER = "[UNRESOLVED_MATH_GLYPH]"

_EMBED_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_embedding_model() -> TextEmbedding:
    """Load and cache the local FastEmbed model instance."""
    return TextEmbedding(model_name=MODEL_NAME)


def embed_query_text(query: str) -> list[float]:
    """Generate a single query embedding vector safely."""
    model = get_embedding_model()
    with _EMBED_LOCK:
        vector = list(model.query_embed([query]))[0]
    values = [float(v) for v in vector]
    if len(values) != DIMENSION or not all(math.isfinite(v) for v in values):
        raise RuntimeError("Generated query embedding vector is invalid.")
    return values


def generate_embeddings(chunks_data: dict, batch_size: int = 32) -> dict:
    """Generate and validate local FastEmbed embeddings for document chunks."""
    if not isinstance(chunks_data, dict):
        raise ValueError("Invalid chunks payload.")

    resource_id = chunks_data.get("resource_id")
    if not resource_id:
        raise ValueError("Missing resource_id in chunks data.")

    chunks = chunks_data.get("chunks", [])
    if not chunks:
        raise ValueError("No chunks available.")

    seen_ids: set[str] = set()
    texts: list[str] = []
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        if not chunk_id or not isinstance(chunk_id, str):
            raise ValueError("Chunk is missing a valid chunk_id.")
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected: {chunk_id}")
        seen_ids.add(chunk_id)

        cleaned = chunk.get("search_text", "").replace(MARKER, " ").strip()
        if not cleaned:
            cleaned = chunk.get("text", "").strip()
        if not cleaned:
            raise ValueError(f"Chunk {chunk_id} has no usable text.")
        texts.append(cleaned)

    model = get_embedding_model()
    with _EMBED_LOCK:
        vectors = list(model.embed(texts, batch_size=batch_size))

    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding count does not match chunk count.")

    output = []
    for chunk, vector in zip(chunks, vectors):
        values = [float(v) for v in vector]

        if len(values) != DIMENSION:
            raise ValueError(f"Unexpected dimension: {chunk['chunk_id']}")

        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"Invalid vector: {chunk['chunk_id']}")

        output.append({
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "page_chunk_index": chunk["page_chunk_index"],
            "text": chunk["text"],
            "unresolved_glyph_count": chunk.get("unresolved_glyph_count", 0),
            "content_features": chunk.get("content_features", {}),
            "embedding": values,
        })

    return {
        "resource_id": resource_id,
        "embedding_model": MODEL_NAME,
        "embedding_dimension": DIMENSION,
        "total_embeddings": len(output),
        "embedding_method": "local_fastembed",
        "content_analysis_version": chunks_data.get("content_analysis_version"),
        "chunks": output,
    }


def save_embeddings_file(embeddings_data: dict, output_path: Path) -> Path:
    """Persist embeddings JSON atomically without indentation bloat."""
    atomic_write_json(output_path, embeddings_data, indent=None)
    return output_path


if __name__ == "__main__":
    resource_id = "52db34dc-13bf-4966-a6e4-1926eceb3f64"
    folder = Path("storage/processed")
    source = folder / f"{resource_id}_chunks.json"
    destination = folder / f"{resource_id}_embeddings.json"

    if not source.exists():
        raise FileNotFoundError(f"Chunk file not found: {source}")

    data = json.loads(source.read_text(encoding="utf-8"))
    print(f"Generating embeddings for {len(data['chunks'])} chunks...")

    result = generate_embeddings(data)
    save_embeddings_file(result, destination)

    print("\n========== EMBEDDING RESULTS ==========")
    print("Model:", result["embedding_model"])
    print("Dimensions:", result["embedding_dimension"])
    print("Total embeddings:", result["total_embeddings"])
    print("Output:", destination.resolve())
    print("=======================================")
    print("SUCCESS")
