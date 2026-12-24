"""Answer correctness, faithfulness, and citation accuracy."""

from __future__ import annotations

import json
import re
import string
from collections import Counter

from evaluation.retrieval_metrics import mean
from src.cleaning import clean_text


def normalize_answer(text):
    def remove_articles(value):
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value):
        return " ".join(value.split())

    def remove_punc(value):
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    lowered = (text or "").lower()
    return white_space_fix(remove_articles(remove_punc(lowered)))


def token_f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens and not ground_truth_tokens:
        return 1.0
    if not prediction_tokens or not ground_truth_tokens:
        return 0.0
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def gold_answer_text(answer):
    if answer.get("unanswerable"):
        return "Unanswerable"
    if answer.get("extractive_spans"):
        return ", ".join(answer["extractive_spans"])
    if answer.get("free_form_answer"):
        return answer["free_form_answer"]
    if answer.get("yes_no") is True:
        return "Yes"
    if answer.get("yes_no") is False:
        return "No"
    return ""


def gold_answers(question, cleaned=True):
    answers = []
    seen = set()
    for answer in question.get("answers") or []:
        text = gold_answer_text(answer).strip()
        if cleaned and text and text != "Unanswerable":
            text = clean_text(text)
        if text and text not in seen:
            seen.add(text)
            answers.append(text)
    return answers


def answer_correctness(prediction, question):
    references = gold_answers(question, cleaned=True)
    if not references:
        return 0.0
    return max(token_f1_score(prediction, reference) for reference in references)


def citation_scores(cited_chunk_ids, relevant_ids, context_ids):
    cited = []
    seen = set()
    for chunk_id in cited_chunk_ids or []:
        if chunk_id not in seen:
            cited.append(chunk_id)
            seen.add(chunk_id)
    relevant = set(relevant_ids)
    context_relevant = set(context_ids) & relevant
    cited_set = set(cited)

    if cited:
        precision = len(cited_set & relevant) / len(cited_set)
    else:
        precision = 0.0

    if context_relevant:
        recall = len(cited_set & context_relevant) / len(context_relevant)
    else:
        recall = 1.0 if not cited else 0.0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (2 * precision * recall) / (precision + recall)

    return {
        "citation_precision": precision,
        "citation_recall": recall,
        "citation_accuracy": f1,
        "cited_count": len(cited),
        "cited_relevant_count": len(cited_set & relevant),
        "context_relevant_count": len(context_relevant),
    }


def parse_json_object(content):
    text = (content or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("judge response is not a JSON object")
    return payload


def judge_answer(question, hits, answer, gold, model, client):
    passages = []
    for hit in hits:
        passages.append(f"chunk_id: {hit['chunk_id']}\n{hit['text']}")
    gold_block = "\n".join(f"- {item}" for item in gold) or "- (none)"
    messages = [
        {
            "role": "system",
            "content": (
                "You score one RAG answer. Return a JSON object with keys "
                "correct (boolean), faithful (boolean), and reason (string). "
                "Judge the two labels separately. "
                "correct is true only when the predicted answer matches at least one "
                "gold answer in meaning. Ignore the passages when deciding correct. "
                "A fluent answer about the wrong paper is not correct. "
                "faithful is true only when every factual claim in the predicted answer "
                "is supported by the passages. Ignore the gold answers when deciding "
                "faithful. A refusal is faithful when the passages do not contain enough "
                "information to answer. Do not use outside knowledge to mark an "
                "unsupported answer as faithful."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{question}\n\n"
                f"Gold answers:\n{gold_block}\n\n"
                f"Passages:\n{chr(10).join(passages) if passages else '(no passages)'}\n\n"
                f"Predicted answer:\n{answer}"
            ),
        },
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
    )
    payload = parse_json_object(response.choices[0].message.content)
    return {
        "judge_correct": bool(payload.get("correct")),
        "judge_faithful": bool(payload.get("faithful")),
        "judge_reason": str(payload.get("reason") or "").strip(),
    }


def aggregate_generation_scores(rows):
    return {
        "answer_correctness_f1": mean(row["answer_correctness"] for row in rows),
        "answer_correctness_judge": mean(
            1.0 if row.get("judge_correct") else 0.0 for row in rows
        ),
        "faithfulness": mean(1.0 if row.get("judge_faithful") else 0.0 for row in rows),
        "citation_accuracy": mean(row["citation_accuracy"] for row in rows),
        "citation_precision": mean(row["citation_precision"] for row in rows),
        "citation_recall": mean(row["citation_recall"] for row in rows),
    }
