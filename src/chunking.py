import json
from pathlib import Path

from src.cleaning import MIN_TOKENS
from src.tokenization import count_tokens, get_tokenizer


ROOT = Path(__file__).resolve().parents[1]


PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_DIR = ROOT / "data" / "chunks"


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def paragraph_chunking(text):
    return [text] if text.strip() else []


def token_windows(text, chunk_size=256, overlap=32):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    tokenizer = get_tokenizer()
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    offsets = encoded["offset_mapping"]
    token_count = len(offsets)

    if token_count == 0:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, token_count, step):
        window_end = min(start + chunk_size, token_count)
        end = window_end
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        chunk = text[char_start:char_end].strip()
        while chunk and count_tokens(chunk) > chunk_size and end > start + 1:
            end -= 1
            char_end = offsets[end - 1][1]
            chunk = text[char_start:char_end].strip()
        if chunk:
            chunks.append(chunk)
        if window_end >= token_count:
            break

    return chunks


def chunk_documents(
    documents,
    strategy="fixed",
    chunk_size=256,
    overlap=32,
    min_tokens=MIN_TOKENS,
):

    all_chunks = []

    for document in documents:

        text = document["text"]

        if strategy == "paragraph":

            chunks = paragraph_chunking(text)

        elif strategy == "fixed":

            chunks = token_windows(
                text,
                chunk_size,
                overlap
            )

        else:
            raise ValueError("Unknown chunking strategy")

        for idx, chunk in enumerate(chunks):

            token_count = count_tokens(chunk)
            is_caption = "_caption_" in document["document_id"]
            if token_count < min_tokens and not is_caption:
                continue

            all_chunks.append({
                "chunk_id": f"{document['document_id']}_chunk_{idx}",
                "document_id": document["document_id"],
                "paper_id": document["paper_id"],
                "title": document["title"],
                "section": document["section"],
                "text": chunk,
                "word_count": len(chunk.split()),
                "token_count": token_count,
                "strategy": strategy,
                "split": document["split"]
            })

    return all_chunks


def main():

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    splits = ["train", "dev", "test"]

    configurations = [
        ("paragraph", 0, 0),
        ("fixed", 256, 32),
    ]

    for split in splits:

        documents = load_json(
            PROCESSED_DIR / f"{split}_documents_cleaned.json"
        )

        for strategy, size, overlap in configurations:

            chunks = chunk_documents(
                documents,
                strategy=strategy,
                chunk_size=size,
                overlap=overlap
            )

            filename = (
                f"{split}_{strategy}_{size}_{overlap}.json"
            )

            save_json(chunks, CHUNKS_DIR / filename)

            average_tokens = (
                sum(c["token_count"] for c in chunks)
                / len(chunks)
                if chunks else 0
            )

            print(f"\nSplit: {split}")
            print(f"Strategy: {strategy}")
            print(f"Chunk size: {size}")
            print(f"Overlap: {overlap}")
            print(f"Total chunks: {len(chunks)}")
            print(f"Average tokens: {average_tokens:.2f}")


if __name__ == "__main__":
    main()
