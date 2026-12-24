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

from src.hybrid_search import keyword_retrieve, reciprocal_rank_fusion
from src.query_rewrite import rewrite_query
from src.reranking import rerank

MODEL_NAME = "BAAI/bge-base-en-v1.5"
LARGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K = 5
CANDIDATE_K = 20
PREVIEW_CHARS = 160
ACCESS_LEVELS = ("public", "internal")
EMBEDDING_STORES = {
    "base": {
        "model_name": MODEL_NAME,
        "sql": "c.embedding",
        "join": "",
    },
    "large": {
        "model_name": LARGE_MODEL_NAME,
        "sql": "e.embedding",
        "join": (
            "INNER JOIN chunk_embeddings_bge_large AS e "
            "ON e.chunk_id = c.chunk_id"
        ),
    },
}


def embedding_store_config(store="base"):
    if store not in EMBEDDING_STORES:
        raise ValueError("embedding store must be base or large")
    return EMBEDDING_STORES[store]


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


def encode_question(question, model=None, model_name=MODEL_NAME):
    if model is None:
        model = SentenceTransformer(model_name)
    return model.encode(
        QUERY_PREFIX + question,
        normalize_embeddings=True,
    )


def preview_text(text, limit=PREVIEW_CHARS):
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def hit_from_row(paper_id, access_level, chunk_id, distance, text):
    return {
        "paper_id": paper_id,
        "access_level": access_level,
        "chunk_id": chunk_id,
        "distance": float(distance) if distance is not None else None,
        "text": text,
        "preview": preview_text(text),
    }


def vector_retrieve(
    question,
    access,
    top_k=TOP_K,
    model=None,
    embedding=None,
    store="base",
    paper_id=None,
):
    levels = allowed_access_levels(access)
    config = embedding_store_config(store)
    if embedding is None:
        embedding = encode_question(
            question,
            model=model,
            model_name=config["model_name"],
        )

    paper_filter = "AND c.paper_id = %s" if paper_id else ""
    params = [embedding, levels]
    if paper_id:
        params.append(paper_id)
    params.extend([embedding, top_k])

    with _connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    c.paper_id,
                    dv.access_level,
                    c.chunk_id,
                    {config["sql"]} <=> %s AS distance,
                    c.text
                FROM chunks AS c
                {config["join"]}
                INNER JOIN document_versions AS dv
                    ON dv.paper_id = c.paper_id
                   AND dv.version = c.version
                WHERE dv.status = 'active'
                  AND dv.access_level = ANY(%s)
                  {paper_filter}
                ORDER BY {config["sql"]} <=> %s
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

    return [hit_from_row(*row) for row in rows]


def retrieve(
    question,
    access,
    top_k=TOP_K,
    model=None,
    store="base",
    rewrite=False,
    paper_id=None,
):
    levels = allowed_access_levels(access)
    config = embedding_store_config(store)
    search_query = rewrite_query(question) if rewrite else question
    embedding = encode_question(
        search_query,
        model=model,
        model_name=config["model_name"],
    )
    vector_hits = vector_retrieve(
        search_query,
        access,
        top_k=top_k,
        model=model,
        embedding=embedding,
        store=store,
        paper_id=paper_id,
    )
    keyword_hits = keyword_retrieve(
        search_query,
        access,
        top_k,
        embedding,
        _connect,
        hit_from_row,
        levels,
        embedding_sql=config["sql"],
        embedding_join=config["join"],
        paper_id=paper_id,
    )
    if not keyword_hits:
        return vector_hits
    return reciprocal_rank_fusion([vector_hits, keyword_hits], top_k)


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
