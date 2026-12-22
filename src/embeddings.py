import json
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks" / "dev_fixed_tokens_256_32.json"
OUTPUT_DIR = ROOT / "data" / "embeddings"
OUTPUT_PATH = OUTPUT_DIR / "dev_fixed_tokens_256_32.json"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 32


def encode_chunks(chunks_path=CHUNKS_PATH, output_path=OUTPUT_PATH):
    model = SentenceTransformer(MODEL_NAME)

    with chunks_path.open(encoding="utf-8") as file:
        chunks = json.load(file)

    print("Chunks:", len(chunks))
    print("First chunk_id:", chunks[0]["chunk_id"])

    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print("Vectors:", len(vectors))
    print("Dimension:", len(vectors[0]))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for chunk, vector in zip(chunks, vectors):
        records.append({
            "chunk_id": chunk["chunk_id"],
            "embedding": vector.tolist(),
        })

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(records, file)

    print("Saved:", output_path)
    print("Saved vectors:", len(records))
    return {
        "chunks": len(chunks),
        "vectors": len(records),
        "dimension": len(vectors[0]),
        "path": str(output_path),
    }


def main():
    started = time.perf_counter()
    encode_chunks()
    seconds = time.perf_counter() - started
    print(f"embeddings seconds: {seconds:.6f}")
    return seconds


if __name__ == "__main__":
    main()
