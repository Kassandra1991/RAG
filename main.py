import time

from src.chunking import CHUNKS_DIR, PROCESSED_DIR, chunk_documents, load_json as load_chunks_json, save_json as save_chunks_json
from src.cleaning import MIN_TOKENS, clean_documents
from src.ingestion import RAW_DIR, ingest_data, load_json, save_json
from src.tokenization import TOKENIZER_NAME, get_tokenizer


SPLIT = "dev"

CHUNK_CONFIGS = [
    ("paragraph", 0, 0),
    ("fixed", 256, 32),
]


def chunk_output_path(split, strategy, size, overlap):
    if strategy == "fixed":
        return CHUNKS_DIR / f"{split}_{strategy}_tokens_{size}_{overlap}.json"
    return CHUNKS_DIR / f"{split}_{strategy}_{size}_{overlap}.json"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    ingest_started = time.perf_counter()
    raw_path = RAW_DIR / f"qasper-{SPLIT}-v0.3.json"
    data = load_json(raw_path)
    documents, questions = ingest_data(data, SPLIT)

    documents_path = PROCESSED_DIR / f"{SPLIT}_documents.json"
    questions_path = PROCESSED_DIR / f"{SPLIT}_questions.json"
    save_json(documents, documents_path)
    save_json(questions, questions_path)
    ingest_seconds = time.perf_counter() - ingest_started

    cleaning_started = time.perf_counter()
    print(f"Loading tokenizer: {TOKENIZER_NAME}")
    get_tokenizer()

    cleaned_documents, cleaning_stats = clean_documents(
        documents,
        data,
        SPLIT,
        min_tokens=MIN_TOKENS,
    )
    cleaned_path = PROCESSED_DIR / f"{SPLIT}_documents_cleaned.json"
    save_json(cleaned_documents, cleaned_path)
    cleaning_seconds = time.perf_counter() - cleaning_started

    chunking_started = time.perf_counter()
    chunked_documents = load_chunks_json(cleaned_path)
    chunk_outputs = []
    example_chunk = None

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
        chunk_outputs.append((strategy, size, overlap, output_path, len(chunks)))
        if example_chunk is None and chunks:
            example_chunk = chunks[0]
    chunking_seconds = time.perf_counter() - chunking_started

    print(f"Split: {SPLIT}")
    print(f"Documents before cleaning: {cleaning_stats['documents_before']}")
    print(f"Documents after cleaning: {cleaning_stats['documents_after']}")
    print(f"Captions kept: {cleaning_stats['captions_kept']}")
    print(f"Captions skipped: {cleaning_stats['captions_skipped']}")
    print(f"Questions: {len(questions)}")
    print(f"Documents path: {documents_path}")
    print(f"Cleaned documents path: {cleaned_path}")
    print(f"Questions path: {questions_path}")
    print(f"Chunks: {sum(count for *_, count in chunk_outputs)}")
    for strategy, size, overlap, output_path, count in chunk_outputs:
        print(
            f"Chunks per strategy: {strategy} size={size} overlap={overlap} "
            f"count={count} path={output_path}"
        )
    if example_chunk is not None:
        print(
            "Example chunk token count: "
            f"{example_chunk['token_count']} "
            f"(chunk_id={example_chunk['chunk_id']}, strategy={example_chunk['strategy']})"
        )
    print(f"ingest seconds: {ingest_seconds:.6f} (documents={len(documents)}, questions={len(questions)})")
    print(
        f"cleaning seconds: {cleaning_seconds:.6f} "
        f"(documents={cleaning_stats['documents_after']})"
    )
    print(
        f"chunking seconds: {chunking_seconds:.6f} "
        f"(chunks={sum(count for *_, count in chunk_outputs)})"
    )


if __name__ == "__main__":
    main()
