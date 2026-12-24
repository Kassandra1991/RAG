import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.reranking import rerank

MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 5
CANDIDATE_K = 20
PREVIEW_CHARS = 160
ACCESS_LEVELS = ("public", "internal")


def _connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def allowed_access_levels(access):
    if access == "public":
        return ["public"]
    if access == "internal":
        return ["public", "internal"]
    raise ValueError("access must be public or internal")


def encode_question(question, model=None):
    if model is None:
        model = SentenceTransformer(MODEL_NAME)
    return model.encode(
        QUERY_PREFIX + question,
        normalize_embeddings=True,
    )


def preview_text(text, limit=PREVIEW_CHARS):
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def retrieve(question, access, top_k=TOP_K, model=None):
    levels = allowed_access_levels(access)
    embedding = encode_question(question, model=model)

    with _connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.paper_id,
                    dv.access_level,
                    c.chunk_id,
                    c.embedding <=> %s AS distance,
                    c.text
                FROM chunks AS c
                INNER JOIN document_versions AS dv
                    ON dv.paper_id = c.paper_id
                   AND dv.version = c.version
                WHERE dv.status = 'active'
                  AND dv.access_level = ANY(%s)
                ORDER BY c.embedding <=> %s
                LIMIT %s
                """,
                (embedding, levels, embedding, top_k),
            )
            rows = cur.fetchall()

    hits = []
    for paper_id, access_level, chunk_id, distance, text in rows:
        hits.append(
            {
                "paper_id": paper_id,
                "access_level": access_level,
                "chunk_id": chunk_id,
                "distance": float(distance),
                "text": text,
                "preview": preview_text(text),
            }
        )
    return hits


def print_hits(hits):
    print("Hits:", len(hits))
    for index, hit in enumerate(hits, start=1):
        print(
            f"{index}. paper_id={hit['paper_id']} "
            f"access_level={hit['access_level']} "
            f"chunk_id={hit['chunk_id']} "
            f"distance={hit['distance']:.6f}"
        )
        print(f"   {hit['preview']}")


def print_reranked_hits(hits):
    print("Hits:", len(hits))
    for index, hit in enumerate(hits, start=1):
        print(
            f"{index}. paper_id={hit['paper_id']} "
            f"access_level={hit['access_level']} "
            f"chunk_id={hit['chunk_id']} "
            f"score={hit['score']:.6f}"
        )
        print(f"   {hit['preview']}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Retrieve and rerank chunks for a question"
    )
    parser.add_argument("question", help="Question text")
    parser.add_argument(
        "--access",
        default="public",
        help="Caller access: public or internal",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.access not in ACCESS_LEVELS:
        print(
            "error: --access must be public or internal",
            file=sys.stderr,
        )
        return 2

    question = args.question.strip()
    if not question:
        print("error: question text is required", file=sys.stderr)
        return 2

    candidates = retrieve(question, args.access, top_k=CANDIDATE_K)
    hits = rerank(question, candidates, top_k=TOP_K)
    print_reranked_hits(hits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
