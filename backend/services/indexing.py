import math
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from backend.services.embedding import DIMENSION as EXPECTED_DIMENSION
from backend.services.embedding import MODEL_NAME as EXPECTED_MODEL_NAME
from backend.services.storage_utils import resource_lock, validate_resource_id
from backend.services.vector_store import (
    COLLECTION_NAME,
    VECTOR_DISTANCE,
    qdrant_session,
)


def deterministic_point_id(chunk_id: str) -> str:
    """Compute the deterministic UUID5 Qdrant point ID for a chunk ID."""
    if not chunk_id or not isinstance(chunk_id, str):
        raise ValueError("chunk_id must be a non-empty string.")
    return str(uuid5(NAMESPACE_URL, chunk_id))


def validate_collection_config(client: QdrantClient) -> None:
    """Verify an existing Qdrant collection matches the required vector config."""
    info = client.get_collection(COLLECTION_NAME)
    vectors_cfg = info.config.params.vectors

    if not isinstance(vectors_cfg, models.VectorParams):
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' has an unexpected vector configuration."
        )

    if vectors_cfg.size != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' vector size mismatch: "
            f"expected {EXPECTED_DIMENSION}, got {vectors_cfg.size}."
        )

    if vectors_cfg.distance != VECTOR_DISTANCE:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' distance metric mismatch: "
            f"expected {VECTOR_DISTANCE}, got {vectors_cfg.distance}."
        )


def ensure_collection(client: QdrantClient) -> None:
    """Create the collection only if missing; otherwise validate its configuration."""
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=EXPECTED_DIMENSION,
                distance=VECTOR_DISTANCE,
            ),
        )
        return

    validate_collection_config(client)


def _validate_and_build_points(
    resource_id: str,
    embeddings_data: dict,
) -> tuple[list[models.PointStruct], set[str]]:
    """Validate embedding payloads, ownership, vectors, and chunk uniqueness."""
    if not isinstance(embeddings_data, dict):
        raise ValueError("Invalid embeddings payload.")

    if embeddings_data.get("resource_id") != resource_id:
        raise ValueError("Embeddings resource_id does not match target resource.")

    embedding_model = embeddings_data.get("embedding_model")
    if embedding_model != EXPECTED_MODEL_NAME:
        raise ValueError(
            f"Unsupported embedding model '{embedding_model}'; "
            f"expected '{EXPECTED_MODEL_NAME}'."
        )

    embedding_dimension = embeddings_data.get("embedding_dimension")
    if embedding_dimension != EXPECTED_DIMENSION:
        raise ValueError(
            f"Unexpected embedding dimension {embedding_dimension}; "
            f"expected {EXPECTED_DIMENSION}."
        )

    chunks = embeddings_data.get("chunks", [])
    if not chunks:
        raise ValueError("No embedded chunks available to index.")

    seen_chunk_ids: set[str] = set()
    points: list[models.PointStruct] = []
    point_ids: set[str] = set()

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        if not chunk_id or not isinstance(chunk_id, str):
            raise ValueError("Embedded chunk is missing a valid chunk_id.")

        if not chunk_id.startswith(f"{resource_id}-"):
            raise ValueError(
                f"Chunk '{chunk_id}' does not belong to resource '{resource_id}'."
            )

        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id detected: {chunk_id}")
        seen_chunk_ids.add(chunk_id)

        vector = chunk.get("embedding")
        if not isinstance(vector, list) or len(vector) != EXPECTED_DIMENSION:
            raise ValueError(f"Invalid vector length for chunk '{chunk_id}'.")

        float_vector: list[float] = []
        for value in vector:
            try:
                num = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Non-numeric vector value in chunk '{chunk_id}'."
                ) from exc
            if not math.isfinite(num):
                raise ValueError(
                    f"Non-finite vector value in chunk '{chunk_id}'."
                )
            float_vector.append(num)

        page_number = chunk.get("page_number")
        page_chunk_index = chunk.get("page_chunk_index")
        text = chunk.get("text")
        if not isinstance(page_number, int) or page_number < 1:
            raise ValueError(f"Invalid page_number in chunk '{chunk_id}'.")
        if not isinstance(page_chunk_index, int) or page_chunk_index < 1:
            raise ValueError(f"Invalid page_chunk_index in chunk '{chunk_id}'.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty text in chunk '{chunk_id}'.")

        point_id = deterministic_point_id(chunk_id)
        point_ids.add(point_id)

        points.append(
            models.PointStruct(
                id=point_id,
                vector=float_vector,
                payload={
                    "resource_id": resource_id,
                    "chunk_id": chunk_id,
                    "page_number": page_number,
                    "page_chunk_index": page_chunk_index,
                    "text": text,
                    "unresolved_glyph_count": chunk.get("unresolved_glyph_count", 0),
                    "content_features": chunk.get("content_features", {}),
                    "content_analysis_version": embeddings_data.get(
                        "content_analysis_version"
                    ),
                    "embedding_model": embedding_model,
                    "embedding_method": embeddings_data.get(
                        "embedding_method", "local_fastembed"
                    ),
                },
            )
        )

    return points, point_ids


def _scroll_resource_point_ids(client: QdrantClient, resource_id: str) -> list[str]:
    """List all Qdrant point IDs currently stored for a specific resource."""
    resource_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="resource_id",
                match=models.MatchValue(value=resource_id),
            )
        ]
    )

    existing_ids: list[str] = []
    offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=resource_filter,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for point in records:
            existing_ids.append(str(point.id))
        if next_offset is None:
            break
        offset = next_offset

    return existing_ids


def index_resource_embeddings(
    resource_id: str,
    embeddings_data: dict,
    batch_size: int = 64,
) -> dict:
    """Upsert resource vectors in batches and safely prune stale points for that resource."""
    validate_resource_id(resource_id)
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    points, new_point_ids = _validate_and_build_points(resource_id, embeddings_data)

    batches = 0
    stale_ids: list[str] = []

    with resource_lock(resource_id), qdrant_session() as client:
        ensure_collection(client)

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=batch,
                wait=True,
            )
            batches += 1

        # Only prune stale points after every replacement batch succeeded.
        existing_ids = _scroll_resource_point_ids(client, resource_id)
        stale_ids = [pid for pid in existing_ids if pid not in new_point_ids]

        if stale_ids:
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.PointIdsList(points=stale_ids),
                wait=True,
            )

        info = client.get_collection(COLLECTION_NAME)
        total_collection_points = info.points_count

    return {
        "resource_id": resource_id,
        "collection": COLLECTION_NAME,
        "indexed_count": len(points),
        "batches": batches,
        "stale_points_removed": len(stale_ids),
        "total_collection_points": total_collection_points,
        "vector_dimension": EXPECTED_DIMENSION,
        "distance": VECTOR_DISTANCE.value,
    }


def delete_resource_points(resource_id: str) -> int:
    """Remove all indexed Qdrant points belonging strictly to resource_id."""
    validate_resource_id(resource_id)

    with resource_lock(resource_id), qdrant_session() as client:
        if not client.collection_exists(COLLECTION_NAME):
            return 0
        existing_ids = _scroll_resource_point_ids(client, resource_id)
        if not existing_ids:
            return 0
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.PointIdsList(points=existing_ids),
            wait=True,
        )
        return len(existing_ids)
