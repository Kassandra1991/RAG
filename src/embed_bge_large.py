"""Re-embed existing chunks with BAAI/bge-large-en-v1.5 into a separate store."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

MODEL_NAME = "BAAI/bge-large-en-v1.5"
BATCH_SIZE = 16
OUTPUT_PATH = ROOT / "data" / "embeddings" / "dev_fixed_tokens_256_32_bge_large_en_v15.json"
TABLE_NAME = "chunk_embeddings_bge_large"


def connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def load_existing_chunks():
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT chunk_id, text
                FROM chunks
                ORDER BY chunk_id
                """
            )
            rows = cur.fetchall()
    return [{"chunk_id": chunk_id, "text": text} for chunk_id, text in rows]


def encode_chunks(chunks):
    model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    records = []
    for chunk, vector in zip(chunks, vectors):
        records.append(
            {
                "chunk_id": chunk["chunk_id"],
                "embedding": vector.tolist(),
            }
        )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(records), encoding="utf-8")
    return records, len(vectors[0])


def store_vectors(records, dimension):
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    chunk_id text PRIMARY KEY REFERENCES chunks(chunk_id),
                    embedding vector({dimension}) NOT NULL
                )
                """
            )
            for record in records:
                cur.execute(
                    f"""
                    INSERT INTO {TABLE_NAME} (chunk_id, embedding)
                    VALUES (%s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET embedding = EXCLUDED.embedding
                    """,
                    (record["chunk_id"], record["embedding"]),
                )
            cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
            large_rows = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL")
            base_rows = cur.fetchone()[0]
            cur.execute("SELECT vector_dims(embedding) FROM chunks LIMIT 1")
            base_dims = cur.fetchone()[0]
        conn.commit()
    return {
        "large_rows": large_rows,
        "base_rows": base_rows,
        "base_dims": base_dims,
    }


def main():
    started = time.perf_counter()
    chunks = load_existing_chunks()
    print("Chunks:", len(chunks), flush=True)
    encode_started = time.perf_counter()
    records, dimension = encode_chunks(chunks)
    encode_seconds = time.perf_counter() - encode_started
    print("Vectors:", len(records), "dimension:", dimension, flush=True)
    print("Saved:", OUTPUT_PATH, flush=True)
    load_started = time.perf_counter()
    counts = store_vectors(records, dimension)
    load_seconds = time.perf_counter() - load_started
    total = time.perf_counter() - started
    print("Large rows:", counts["large_rows"])
    print("Base rows kept:", counts["base_rows"], "dims", counts["base_dims"])
    print(f"encode seconds: {encode_seconds:.6f}")
    print(f"load seconds: {load_seconds:.6f}")
    print(f"total seconds: {total:.6f}")


if __name__ == "__main__":
    main()
