import json
import os
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CHUNKS_PATH = ROOT / "data" / "chunks" / "dev_fixed_tokens_256_32.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings" / "dev_fixed_tokens_256_32.json"


def _connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def postgres_skip_reason():
    missing = [
        name
        for name in (
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_DB",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
        )
        if not os.environ.get(name)
    ]
    if missing:
        return "Postgres settings are missing: " + ", ".join(missing)

    try:
        with _connect() as conn:
            conn.execute("SELECT 1")
    except Exception as exc:
        detail = str(exc).splitlines()[0].strip()
        if len(detail) > 240:
            detail = detail[:240]
        return f"Postgres is not reachable: {type(exc).__name__}: {detail}"
    return None


def load_vectors(chunks_path=CHUNKS_PATH, embeddings_path=EMBEDDINGS_PATH):
    chunks = json.loads(chunks_path.read_text())
    vectors = {
        row["chunk_id"]: row["embedding"]
        for row in json.loads(embeddings_path.read_text())
    }

    with _connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for chunk in chunks:
                cur.execute(
                    """
                    INSERT INTO chunks (chunk_id, document_id, paper_id, section, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                    (
                        chunk["chunk_id"],
                        chunk["document_id"],
                        chunk["paper_id"],
                        chunk["section"],
                        chunk["text"],
                        vectors[chunk["chunk_id"]],
                    ),
                )
            cur.execute("SELECT count(*) FROM chunks")
            rows = cur.fetchone()[0]
        conn.commit()

    print("Rows:", rows)
    return {
        "chunks": len(chunks),
        "vectors": len(vectors),
        "rows": rows,
    }


def main():
    reason = postgres_skip_reason()
    if reason:
        print("vector_load skipped:", reason)
        return None

    started = time.perf_counter()
    load_vectors()
    seconds = time.perf_counter() - started
    print("Load seconds:", round(seconds, 2))
    print(f"vector_load seconds: {seconds:.6f}")
    return seconds


if __name__ == "__main__":
    main()
