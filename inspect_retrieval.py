import json
from pathlib import Path
from collections import Counter
from backend.services.semantic_search import tokenize, bm25_scores

resource_id = "52db34dc-13bf-4966-a6e4-1926eceb3f64"
path = Path("storage/processed") / f"{resource_id}_chunks.json"

data = json.loads(path.read_text(encoding="utf-8"))
chunks = data["chunks"]

documents = {
    chunk["chunk_id"]: {
        "text": chunk["text"],
        "page_number": chunk["page_number"]
    }
    for chunk in chunks
}

query = "What is the relationship between electrical power, voltage and current?"

scores = bm25_scores(query, documents)
ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

print("\n========== QUERY TOKENIZATION ==========")
print("Query:", query)
print("Tokens:", tokenize(query, is_query=True))

print("\n========== TOP 12 KEYWORD MATCHES ==========")
for rank, (chunk_id, score) in enumerate(ranked[:12], start=1):
    chunk = next(c for c in chunks if c["chunk_id"] == chunk_id)
    print(
        f"\nRank {rank} | Page {chunk['page_number']} | "
        f"Chunk {chunk_id} | BM25 {score:.4f}"
    )
    print("Text:", chunk["text"][:500].replace("\n", " "))

print("\n========== POWER CONTENT ON PAGE 16 ==========")
for chunk in chunks:
    if chunk["page_number"] == 16:
        print(f"\n--- {chunk['chunk_id']} ---")
        print(chunk["text"][:1200])

print("\n========== POWER CONTENT ON PAGE 7 ==========")
for chunk in chunks:
    if chunk["page_number"] == 7:
        print(f"\n--- {chunk['chunk_id']} ---")
        print(chunk["text"][:900])

print("\n========== PAGE 2 CHECK ==========")
for chunk in chunks:
    if chunk["page_number"] == 2:
        print(f"\n--- {chunk['chunk_id']} | BM25 {scores.get(chunk['chunk_id'], 0):.4f} ---")
        print(chunk["text"][:1000])
