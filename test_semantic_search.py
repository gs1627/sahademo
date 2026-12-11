import json
import math
from pathlib import Path
from fastembed import TextEmbedding

RESOURCE_ID = "52db34dc-13bf-4966-a6e4-1926eceb3f64"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

folder = Path("storage/processed")
path = folder / f"{RESOURCE_ID}_embeddings.json"

data = json.loads(path.read_text(encoding="utf-8"))

model = TextEmbedding(model_name=MODEL_NAME)

query = "What is Ohm's law and how are voltage, current and resistance related?"

query_vector = list(model.query_embed([query]))[0]
query_vector = [float(x) for x in query_vector]

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

results = []

for chunk in data["chunks"]:
    score = cosine_similarity(query_vector, chunk["embedding"])
    results.append({
        "score": score,
        "page": chunk["page_number"],
        "chunk_id": chunk["chunk_id"],
        "text": chunk["text"]
    })

results.sort(key=lambda x: x["score"], reverse=True)

print("\n========== SAHA SEMANTIC SEARCH ==========")
print("Question:", query)

for index, result in enumerate(results[:5], start=1):
    print(f"\n--- RESULT {index} ---")
    print(f"Similarity: {result['score']:.4f}")
    print(f"Page: {result['page']}")
    print(f"Chunk: {result['chunk_id']}")
    print(result["text"][:700])

print("\n==========================================")
