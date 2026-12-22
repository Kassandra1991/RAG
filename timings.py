import json
import time
from pathlib import Path

from src.chunking import CHUNKS_DIR, PROCESSED_DIR, chunk_documents, load_json as load_chunks_json, save_json as save_chunks_json
from src.cleaning import MIN_TOKENS, clean_documents
from src.embeddings import encode_chunks
from src.ingestion import RAW_DIR, ingest_data, load_json, save_json
from src.tokenization import get_tokenizer
from src.vector_store import load_vectors, postgres_skip_reason


SPLIT = "dev"
ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
TIMINGS_PATH = ARTIFACTS_DIR / "timings_dev.json"

CHUNK_CONFIGS = [
    ("paragraph", 0, 0),
    ("fixed", 256, 32),
]


def chunk_output_path(split, strategy, size, overlap):
    if strategy == "fixed":
        return CHUNKS_DIR / f"{split}_{strategy}_tokens_{size}_{overlap}.json"
    return CHUNKS_DIR / f"{split}_{strategy}_{size}_{overlap}.json"


def elapsed(started):
    return round(time.perf_counter() - started, 6)


def print_step(name, record):
    if record.get("skipped"):
        print(f"{name} skipped: {record['reason']}")
        return
    counts = ", ".join(
        f"{key}={value}"
        for key, value in record.items()
        if key != "seconds"
    )
    print(f"{name} seconds: {record['seconds']:.6f} ({counts})")


def run_ingest():
    started = time.perf_counter()
    raw_path = RAW_DIR / f"qasper-{SPLIT}-v0.3.json"
    data = load_json(raw_path)
    documents, questions = ingest_data(data, SPLIT)
    documents_path = PROCESSED_DIR / f"{SPLIT}_documents.json"
    questions_path = PROCESSED_DIR / f"{SPLIT}_questions.json"
    save_json(documents, documents_path)
    save_json(questions, questions_path)
    record = {
        "seconds": elapsed(started),
        "papers": len(data),
        "documents": len(documents),
        "questions": len(questions),
    }
    return data, documents, questions, record


def run_cleaning(documents, data):
    started = time.perf_counter()
    get_tokenizer()
    cleaned_documents, cleaning_stats = clean_documents(
        documents,
        data,
        SPLIT,
        min_tokens=MIN_TOKENS,
    )
    cleaned_path = PROCESSED_DIR / f"{SPLIT}_documents_cleaned.json"
    save_json(cleaned_documents, cleaned_path)
    record = {
        "seconds": elapsed(started),
        "documents_before": cleaning_stats["documents_before"],
        "documents": cleaning_stats["documents_after"],
        "captions_kept": cleaning_stats["captions_kept"],
        "captions_skipped": cleaning_stats["captions_skipped"],
    }
    return cleaned_path, record


def run_chunking(cleaned_path):
    started = time.perf_counter()
    chunked_documents = load_chunks_json(cleaned_path)
    counts = {}
    total = 0
    for strategy, size, overlap in CHUNK_CONFIGS:
        chunks = chunk_documents(
            chunked_documents,
            strategy=strategy,
            chunk_size=size,
            overlap=overlap,
            min_tokens=MIN_TOKENS,
        )
        output_path = chunk_output_path(SPLIT, strategy, size, overlap)
        save_chunks_json(chunks, output_path)
        key = (
            f"{strategy}_tokens_{size}_{overlap}"
            if strategy == "fixed"
            else f"{strategy}_{size}_{overlap}"
        )
        counts[key] = len(chunks)
        total += len(chunks)
    record = {
        "seconds": elapsed(started),
        "chunks": total,
        **counts,
    }
    return record


def run_embeddings():
    started = time.perf_counter()
    result = encode_chunks()
    record = {
        "seconds": elapsed(started),
        "chunks": result["chunks"],
        "vectors": result["vectors"],
        "dimension": result["dimension"],
    }
    return record


def run_vector_load():
    vector_store_path = ROOT / "src" / "vector_store.py"
    if not vector_store_path.exists():
        return {
            "skipped": True,
            "reason": "src/vector_store.py does not exist",
        }

    reason = postgres_skip_reason()
    if reason:
        return {
            "skipped": True,
            "reason": reason,
        }

    started = time.perf_counter()
    try:
        result = load_vectors()
    except Exception as exc:
        detail = str(exc).splitlines()[0].strip()
        if len(detail) > 240:
            detail = detail[:240]
        return {
            "skipped": True,
            "reason": f"Vector load failed: {type(exc).__name__}: {detail}",
        }

    return {
        "seconds": elapsed(started),
        "chunks": result["chunks"],
        "vectors": result["vectors"],
        "rows": result["rows"],
    }


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    data, documents, questions, ingest = run_ingest()
    print_step("ingest", ingest)

    cleaned_path, cleaning = run_cleaning(documents, data)
    print_step("cleaning", cleaning)

    chunking = run_chunking(cleaned_path)
    print_step("chunking", chunking)

    embeddings = run_embeddings()
    print_step("embeddings", embeddings)

    vector_load = run_vector_load()
    print_step("vector_load", vector_load)

    payload = {
        "split": SPLIT,
        "clock": "time.perf_counter",
        "unit": "seconds",
        "ingest": ingest,
        "cleaning": cleaning,
        "chunking": chunking,
        "embeddings": embeddings,
        "vector_load": vector_load,
    }
    TIMINGS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Wrote:", TIMINGS_PATH)


if __name__ == "__main__":
    main()
