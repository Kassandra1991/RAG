import argparse
import hashlib
import json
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

from src.chunking import chunk_documents
from src.cleaning import MIN_TOKENS

CLEANED_DOCUMENTS_PATH = ROOT / "data" / "processed" / "dev_documents_cleaned.json"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 32
CHUNK_STRATEGY = "fixed"
CHUNK_SIZE = 256
CHUNK_OVERLAP = 32
INTERNAL_PAPERS = ("1503.00841", "1601.02403", "1603.01514")
DEMO_PAPER_ID = "1912.01214"
DEMO_EVENT_ID = "demo-staged-update:1912.01214:v2"
DEMO_MARKER = (
    "REPLACEMENT DEMO VERSION 2. This staged copy replaces the original "
    "paper text for the document lifecycle demonstration."
)


def _connect():
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=5,
    )


def load_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def content_hash_for_chunks(chunks):
    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda row: row["chunk_id"]):
        digest.update(chunk["chunk_id"].encode("utf-8"))
        digest.update(b"\n")
        digest.update(chunk["text"].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def replacement_documents(paper_id, documents_path=CLEANED_DOCUMENTS_PATH):
    documents = [
        document
        for document in load_json(documents_path)
        if document["paper_id"] == paper_id
    ]
    if not documents:
        raise ValueError(f"No cleaned documents found for paper {paper_id}")

    replaced = []
    for document in documents:
        updated = dict(document)
        updated["text"] = f"{DEMO_MARKER} {document['text']}"
        replaced.append(updated)
    return replaced


def versioned_chunk_id(chunk_id, version):
    return f"{chunk_id}_v{version}"


def build_replacement_chunks(paper_id, version):
    documents = replacement_documents(paper_id)
    chunks = chunk_documents(
        documents,
        strategy=CHUNK_STRATEGY,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        min_tokens=MIN_TOKENS,
    )
    versioned = []
    for chunk in chunks:
        row = dict(chunk)
        row["chunk_id"] = versioned_chunk_id(chunk["chunk_id"], version)
        versioned.append(row)
    if not versioned:
        raise ValueError(f"Replacement chunking produced no chunks for {paper_id}")
    return versioned


def encode_document_chunks(chunks, model=None):
    if model is None:
        model = SentenceTransformer(MODEL_NAME)
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]


def fetch_event(cur, event_id):
    cur.execute(
        """
        SELECT event_id, paper_id, version
        FROM ingest_events
        WHERE event_id = %s
        """,
        (event_id,),
    )
    return cur.fetchone()


def fetch_versions(cur, paper_id):
    cur.execute(
        """
        SELECT version, status, access_level, content_hash
        FROM document_versions
        WHERE paper_id = %s
        ORDER BY version
        """,
        (paper_id,),
    )
    return cur.fetchall()


def require_public_demo_paper(paper_id, access_level):
    if paper_id in INTERNAL_PAPERS:
        raise ValueError(
            f"paper {paper_id} is internal; this demo does not change internal papers"
        )
    if access_level != "public":
        raise ValueError(
            f"paper {paper_id} has access_level {access_level}; expected public"
        )


def stage_update(paper_id, event_id, model=None):
    with _connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            existing = fetch_event(cur, event_id)
            if existing:
                event_paper_id, version = existing[1], existing[2]
                print("Idempotent replay: event already processed")
                print("event_id:", event_id)
                print("paper_id:", event_paper_id)
                print("version:", version)
                return {
                    "replayed": True,
                    "paper_id": event_paper_id,
                    "version": version,
                    "event_id": event_id,
                }

            versions = fetch_versions(cur, paper_id)
            if not versions:
                raise ValueError(f"paper {paper_id} has no document_versions row")

            active = [row for row in versions if row[1] == "active"]
            if len(active) != 1:
                raise ValueError(
                    f"paper {paper_id} must have exactly one active version"
                )
            access_level = active[0][2]
            require_public_demo_paper(paper_id, access_level)

            staging = [row for row in versions if row[1] == "staging"]
            if staging:
                raise ValueError(
                    f"paper {paper_id} already has a staging version {staging[0][0]}"
                )

            next_version = max(row[0] for row in versions) + 1

        chunks = build_replacement_chunks(paper_id, next_version)
        embeddings = encode_document_chunks(chunks, model=model)
        content_hash = content_hash_for_chunks(chunks)

        with conn.cursor() as cur:
            existing = fetch_event(cur, event_id)
            if existing:
                print("Idempotent replay: event already processed")
                print("event_id:", event_id)
                print("paper_id:", existing[1])
                print("version:", existing[2])
                return {
                    "replayed": True,
                    "paper_id": existing[1],
                    "version": existing[2],
                    "event_id": event_id,
                }

            cur.execute(
                """
                INSERT INTO document_versions (
                    paper_id, version, status, access_level, content_hash
                )
                VALUES (%s, %s, 'staging', %s, %s)
                """,
                (paper_id, next_version, access_level, content_hash),
            )
            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, paper_id, section, text,
                        embedding, version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        chunk["chunk_id"],
                        chunk["document_id"],
                        chunk["paper_id"],
                        chunk["section"],
                        chunk["text"],
                        embedding,
                        next_version,
                    ),
                )
            cur.execute(
                """
                INSERT INTO ingest_events (event_id, paper_id, version)
                VALUES (%s, %s, %s)
                """,
                (event_id, paper_id, next_version),
            )
        conn.commit()

    print("Staged update")
    print("paper_id:", paper_id)
    print("event_id:", event_id)
    print("version:", next_version)
    print("status: staging")
    print("access_level:", access_level)
    print("chunks:", len(chunks))
    print("content_hash:", content_hash)
    return {
        "replayed": False,
        "paper_id": paper_id,
        "version": next_version,
        "event_id": event_id,
        "chunks": len(chunks),
        "content_hash": content_hash,
        "access_level": access_level,
    }


def switch_version(paper_id):
    with _connect() as conn:
        with conn.cursor() as cur:
            versions = fetch_versions(cur, paper_id)
            active = [row for row in versions if row[1] == "active"]
            staging = [row for row in versions if row[1] == "staging"]
            if len(active) != 1:
                raise ValueError(
                    f"paper {paper_id} must have exactly one active version"
                )
            if len(staging) != 1:
                raise ValueError(
                    f"paper {paper_id} must have exactly one staging version"
                )
            require_public_demo_paper(paper_id, active[0][2])
            current_version = active[0][0]
            staged_version = staging[0][0]

            cur.execute(
                """
                UPDATE document_versions
                SET status = 'retired'
                WHERE paper_id = %s
                  AND version = %s
                  AND status = 'active'
                """,
                (paper_id, current_version),
            )
            if cur.rowcount != 1:
                raise RuntimeError("failed to retire the current active version")

            cur.execute(
                """
                UPDATE document_versions
                SET status = 'active'
                WHERE paper_id = %s
                  AND version = %s
                  AND status = 'staging'
                """,
                (paper_id, staged_version),
            )
            if cur.rowcount != 1:
                raise RuntimeError("failed to activate the staged version")
        conn.commit()

    print("Atomic switch")
    print("paper_id:", paper_id)
    print("retired_version:", current_version)
    print("active_version:", staged_version)
    return {
        "paper_id": paper_id,
        "retired_version": current_version,
        "active_version": staged_version,
    }


def rollback_version(paper_id):
    with _connect() as conn:
        with conn.cursor() as cur:
            versions = fetch_versions(cur, paper_id)
            active = [row for row in versions if row[1] == "active"]
            retired = [row for row in versions if row[1] == "retired"]
            if len(active) != 1:
                raise ValueError(
                    f"paper {paper_id} must have exactly one active version"
                )
            if not retired:
                raise ValueError(f"paper {paper_id} has no retired version to restore")
            require_public_demo_paper(paper_id, active[0][2])
            current_version = active[0][0]
            previous_version = max(row[0] for row in retired if row[0] < current_version)

            cur.execute(
                """
                UPDATE document_versions
                SET status = 'retired'
                WHERE paper_id = %s
                  AND version = %s
                  AND status = 'active'
                """,
                (paper_id, current_version),
            )
            if cur.rowcount != 1:
                raise RuntimeError("failed to retire the replacement version")

            cur.execute(
                """
                UPDATE document_versions
                SET status = 'active'
                WHERE paper_id = %s
                  AND version = %s
                  AND status = 'retired'
                """,
                (paper_id, previous_version),
            )
            if cur.rowcount != 1:
                raise RuntimeError("failed to restore the previous version")
        conn.commit()

    print("Rollback")
    print("paper_id:", paper_id)
    print("retired_version:", current_version)
    print("active_version:", previous_version)
    return {
        "paper_id": paper_id,
        "retired_version": current_version,
        "active_version": previous_version,
    }


def cleanup_demo(paper_id, event_id):
    with _connect() as conn:
        with conn.cursor() as cur:
            versions = fetch_versions(cur, paper_id)
            active = [row for row in versions if row[1] == "active"]
            if len(active) != 1 or active[0][0] != 1:
                raise ValueError(
                    f"cleanup requires paper {paper_id} version 1 to be active"
                )

            cur.execute(
                """
                DELETE FROM chunks
                WHERE paper_id = %s
                  AND version <> 1
                """,
                (paper_id,),
            )
            deleted_chunks = cur.rowcount
            cur.execute(
                """
                DELETE FROM document_versions
                WHERE paper_id = %s
                  AND version <> 1
                """,
                (paper_id,),
            )
            deleted_versions = cur.rowcount
            cur.execute(
                """
                DELETE FROM ingest_events
                WHERE event_id = %s
                """,
                (event_id,),
            )
            deleted_events = cur.rowcount
        conn.commit()

    print("Cleanup")
    print("paper_id:", paper_id)
    print("event_id:", event_id)
    print("deleted_chunks:", deleted_chunks)
    print("deleted_versions:", deleted_versions)
    print("deleted_events:", deleted_events)
    return {
        "paper_id": paper_id,
        "event_id": event_id,
        "deleted_chunks": deleted_chunks,
        "deleted_versions": deleted_versions,
        "deleted_events": deleted_events,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage, switch, roll back, or clean up a document version"
    )
    parser.add_argument(
        "command",
        choices=("stage", "switch", "rollback", "cleanup"),
        help="Lifecycle operation to run",
    )
    parser.add_argument(
        "--paper-id",
        default=DEMO_PAPER_ID,
        help="Public paper to update",
    )
    parser.add_argument(
        "--event-id",
        default=DEMO_EVENT_ID,
        help="Idempotency key for the staged ingest",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == "stage":
            stage_update(args.paper_id, args.event_id)
        elif args.command == "switch":
            switch_version(args.paper_id)
        elif args.command == "rollback":
            rollback_version(args.paper_id)
        elif args.command == "cleanup":
            cleanup_demo(args.paper_id, args.event_id)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
