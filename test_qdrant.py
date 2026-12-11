import json
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

RESOURCE_ID = "52db34dc-13bf-4966-a6e4-1926eceb3f64"
COLLECTION = "saha_resource_chunks"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSION = 384

BASE = Path("storage")
PROCESSED = BASE / "processed"
VECTOR_DB = BASE / "vector_db"

VECTOR_DB.mkdir(parents=True, exist_ok=True)

embedding_file = PROCESSED / f"{RESOURCE_ID}_embeddings.json"
data = json.loads(embedding_file.read_text(encoding="utf-8"))

client = QdrantClient(path=str(VECTOR_DB))

try:
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(
                size=DIMENSION,
                distance=models.Distance.COSINE
            )
        )

    points = []

    for chunk in data["chunks"]:
        point_id = str(uuid5(NAMESPACE_URL, chunk["chunk_id"]))

        points.append(
            models.PointStruct(
                id=point_id,
                vector=chunk["embedding"],
                payload={
                    "resource_id": RESOURCE_ID,
                    "chunk_id": chunk["chunk_id"],
                    "page_number": chunk["page_number"],
                    "page_chunk_index": chunk["page_chunk_index"],
                    "text": chunk["text"],
                    "unresolved_glyph_count": chunk["unresolved_glyph_count"],
                    "content_features": chunk.get("content_features", {}),
                    "content_analysis_version": data.get("content_analysis_version"),
                    "embedding_model": data["embedding_model"],
                    "embedding_method": data["embedding_method"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION,
        points=points,
        wait=True
    )

    print("\nINDEXING COMPLETE")
    print("Chunks indexed:", len(points))
    print("Collection:", COLLECTION)

    model = TextEmbedding(model_name=MODEL_NAME)

    queries = [
        "What is Ohm's law and how are voltage, current and resistance related?",
        "Explain the difference between resistance and resistivity.",
        "What happens to current when voltage increases and resistance stays constant?"
    ]

    for query in queries:
        query_vector = list(model.query_embed([query]))[0].tolist()

        response = client.query_points(
            collection_name=COLLECTION,
            query=query_vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="resource_id",
                        match=models.MatchValue(value=RESOURCE_ID)
                    )
                ]
            ),
            limit=3,
            with_payload=True
        )

        print("\n" + "=" * 65)
        print("QUESTION:", query)

        for rank, point in enumerate(response.points, start=1):
            payload = point.payload
            print(f"\nRESULT {rank}")
            print(f"Similarity: {point.score:.4f}")
            print(f"Page: {payload['page_number']}")
            print(f"Chunk: {payload['chunk_id']}")
            print(payload["text"][:450])

    print("\nQDRANT SEMANTIC SEARCH TEST COMPLETED")

finally:
    client.close()
