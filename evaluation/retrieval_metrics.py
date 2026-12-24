"""Retrieval metrics and QASPER gold-evidence mapping."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from src.cleaning import clean_text

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "data" / "processed" / "dev_questions.json"
MIN_OVERLAP_CHARS = 40
FLOAT_PREFIX = re.compile(r"^FLOAT SELECTED:\s*", re.IGNORECASE)


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def mean(values):
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def recall_at_k(retrieved_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    hits = set(retrieved_ids[:k]) & relevant
    return len(hits) / len(relevant)


def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        return 0.0
    hits = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(hits) / k


def reciprocal_rank(retrieved_ids, relevant_ids, k=None):
    relevant = set(relevant_ids)
    ranked = retrieved_ids if k is None else retrieved_ids[:k]
    for index, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / index
    return 0.0


def evidence_strings(question):
    texts = []
    seen = set()
    for answer in question.get("answers") or []:
        if answer.get("unanswerable"):
            continue
        for evidence in answer.get("evidence") or []:
            if not isinstance(evidence, str):
                continue
            value = evidence.strip()
            if not value or value in seen:
                continue
            seen.add(value)
            texts.append(value)
    return texts


def has_gold_evidence(question):
    return bool(evidence_strings(question))


def load_dev_questions(path=QUESTIONS_PATH):
    questions = load_json(path)
    return [question for question in questions if has_gold_evidence(question)]


def _overlap_is_substantial(shorter):
    return len(shorter) >= MIN_OVERLAP_CHARS


def texts_match(left, right):
    a = clean_text(left)
    b = clean_text(right)
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if shorter in longer:
        return _overlap_is_substantial(shorter)
    return False


def evidence_variants(evidence):
    variants = [evidence]
    stripped = FLOAT_PREFIX.sub("", evidence).strip()
    if stripped and stripped != evidence:
        variants.append(stripped)
    return variants


def chunk_matches_evidence(chunk, evidence):
    for variant in evidence_variants(evidence):
        if texts_match(chunk.get("text") or "", variant):
            return True
    return False


def relevant_chunk_ids(question, chunks_by_paper):
    paper_chunks = chunks_by_paper.get(question["paper_id"]) or []
    relevant = []
    seen = set()
    for evidence in evidence_strings(question):
        for chunk in paper_chunks:
            chunk_id = chunk["chunk_id"]
            if chunk_id in seen:
                continue
            if chunk_matches_evidence(chunk, evidence):
                seen.add(chunk_id)
                relevant.append(chunk_id)
    return relevant


def index_chunks_by_paper(chunks):
    by_paper = defaultdict(list)
    for chunk in chunks:
        by_paper[chunk["paper_id"]].append(chunk)
    return by_paper


def visible_chunks(chunks, access):
    if access == "internal":
        allowed = {"public", "internal"}
    elif access == "public":
        allowed = {"public"}
    else:
        raise ValueError("access must be public or internal")
    return [chunk for chunk in chunks if chunk.get("access_level") in allowed]


def score_ranking(retrieved_ids, relevant_ids, k=5, candidate_k=20):
    return {
        "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, k),
        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
        "mrr_at_k": reciprocal_rank(retrieved_ids, relevant_ids, k),
        "mrr_at_candidate_k": reciprocal_rank(retrieved_ids, relevant_ids, candidate_k),
        "recall_at_candidate_k": recall_at_k(retrieved_ids, relevant_ids, candidate_k),
        "relevant_in_top_k": len(set(retrieved_ids[:k]) & set(relevant_ids)),
        "relevant_in_candidates": len(set(retrieved_ids[:candidate_k]) & set(relevant_ids)),
        "relevant_count": len(set(relevant_ids)),
    }


def aggregate_ranking_scores(rows, prefix, candidate_k=20):
    return {
        "recall_at_5": mean(row[f"{prefix}_recall_at_k"] for row in rows),
        "precision_at_5": mean(row[f"{prefix}_precision_at_k"] for row in rows),
        "mrr_at_5": mean(row[f"{prefix}_mrr_at_k"] for row in rows),
        f"mrr_at_{candidate_k}": mean(row[f"{prefix}_mrr_at_candidate_k"] for row in rows),
        f"recall_at_{candidate_k}": mean(
            row[f"{prefix}_recall_at_candidate_k"] for row in rows
        ),
    }
