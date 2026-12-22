import re

from src.tokenization import count_tokens


MIN_TOKENS = 20

MARKER_REPLACEMENTS = (
    (re.compile(r"BIBREF\d*"), "[citation]"),
    (re.compile(r"TABREF\d*"), "[table]"),
    (re.compile(r"FIGREF\d*"), "[figure]"),
)


def clean_text(text):
    if text is None:
        return ""

    cleaned = str(text)
    for pattern, replacement in MARKER_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def paper_evidence_texts(paper):
    texts = []
    for qa in paper.get("qas") or []:
        for item in qa.get("answers") or []:
            answer = item.get("answer") or {}
            for evidence in answer.get("evidence") or []:
                if isinstance(evidence, str) and evidence.strip():
                    texts.append(evidence)
            for evidence in answer.get("highlighted_evidence") or []:
                if isinstance(evidence, str) and evidence.strip():
                    texts.append(evidence)
    return texts


def caption_appears_in_evidence(caption, evidence_texts):
    raw = (caption or "").strip()
    cleaned = clean_text(caption)
    if not raw and not cleaned:
        return False

    for evidence in evidence_texts:
        if raw and raw in evidence:
            return True
        if cleaned and cleaned in clean_text(evidence):
            return True
    return False


def clean_documents(documents, papers, split, min_tokens=MIN_TOKENS):
    cleaned_documents = []
    captions_kept = 0
    captions_skipped = 0

    for document in documents:
        text = clean_text(document.get("text"))
        section = clean_text(document.get("section")) or "Unknown"
        if count_tokens(text) < min_tokens:
            continue

        cleaned = dict(document)
        cleaned["text"] = text
        cleaned["section"] = section
        cleaned_documents.append(cleaned)

    for paper_id, paper in papers.items():
        title = paper.get("title")
        evidence_texts = paper_evidence_texts(paper)
        figures_and_tables = paper.get("figures_and_tables") or []

        for caption_idx, item in enumerate(figures_and_tables):
            if not isinstance(item, dict):
                captions_skipped += 1
                continue

            caption = item.get("caption") or ""
            if not caption_appears_in_evidence(caption, evidence_texts):
                captions_skipped += 1
                continue

            text = clean_text(caption)
            if not text:
                captions_skipped += 1
                continue

            cleaned_documents.append({
                "document_id": f"{paper_id}_caption_{caption_idx}",
                "paper_id": paper_id,
                "title": title,
                "section": "Caption",
                "text": text,
                "split": split,
            })
            captions_kept += 1

    stats = {
        "documents_before": len(documents),
        "documents_after": len(cleaned_documents),
        "captions_kept": captions_kept,
        "captions_skipped": captions_skipped,
    }
    return cleaned_documents, stats
