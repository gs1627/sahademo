from pathlib import Path
import json
from backend.services.embedding import generate_embeddings

resource_id = "52db34dc-13bf-4966-a6e4-1926eceb3f64"
folder = Path("storage/processed")

data = json.loads(
    (folder / f"{resource_id}_chunks.json").read_text(encoding="utf-8")
)

result = generate_embeddings(data)

output = folder / f"{resource_id}_embeddings.json"
output.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

print("Model:", result["embedding_model"])
print("Dimensions:", result["embedding_dimension"])
print("Total embeddings:", result["total_embeddings"])
print("Output:", output.resolve())
print("SUCCESS")
