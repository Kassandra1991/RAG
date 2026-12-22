import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks" / "dev_fixed_tokens_256_32.json"

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

with CHUNKS_PATH.open(encoding="utf-8") as file:
    chunks = json.load(file)

print("Chunks:", len(chunks))
print("First chunk_id:", chunks[0]["chunk_id"])

texts = [chunk["text"] for chunk in chunks]
vectors = model.encode(
    texts,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)

print("Vectors:", len(vectors))
print("Dimension:", len(vectors[0]))
print("First value:", float(vectors[0][0]))

OUTPUT_DIR = ROOT / "data" / "embeddings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "dev_fixed_tokens_256_32.json"

records = []
for chunk, vector in zip(chunks, vectors):
    records.append({
        "chunk_id": chunk["chunk_id"],
        "embedding": vector.tolist(),
    })

with OUTPUT_PATH.open("w", encoding="utf-8") as file:
    json.dump(records, file)

print("Saved:", OUTPUT_PATH)
print("Saved vectors:", len(records))