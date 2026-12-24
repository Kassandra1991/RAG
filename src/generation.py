import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.reranking import rerank
from src.retrieval import ACCESS_LEVELS, CANDIDATE_K, TOP_K, retrieve

REFUSAL_ANSWER = "The passages do not support an answer to this question."


def generation_model():
    model = (os.environ.get("OPENAI_MODEL") or "").strip()
    if not model:
        raise RuntimeError("OPENAI_MODEL is not set")
    return model


def format_passages(hits):
    blocks = []
    for hit in hits:
        blocks.append(f"chunk_id: {hit['chunk_id']}\n{hit['text']}")
    return "\n\n".join(blocks)


def build_messages(question, hits):
    allowed = ", ".join(hit["chunk_id"] for hit in hits) or "(none)"
    system = (
        "Answer only from the passages. Use no outside knowledge. "
        "If the passages do not state the answer, refuse. "
        "A refusal must say that the passages do not support an answer, "
        "set supported to false, and cite no chunk ids. "
        "If you answer, every fact in the answer must appear in the passages, "
        "and you must cite the exact chunk_id of every passage you used. "
        "Return a JSON object with keys answer (string), cited_chunk_ids "
        f"(array of strings), and supported (boolean). cited_chunk_ids must be "
        f"a subset of: {allowed}."
    )
    user = (
        f"Question:\n{question}\n\n"
        f"Passages:\n{format_passages(hits) if hits else '(no passages)'}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_model_json(content):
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
        raise ValueError("model response is not a JSON object")
    return payload


def allowed_citations(cited_chunk_ids, hits):
    allowed = {hit["chunk_id"] for hit in hits}
    ordered = []
    seen = set()
    for chunk_id in cited_chunk_ids or []:
        if not isinstance(chunk_id, str):
            continue
        value = chunk_id.strip()
        if value in allowed and value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def normalize_result(payload, hits):
    answer = str(payload.get("answer") or "").strip()
    supported = payload.get("supported")
    cited = allowed_citations(payload.get("cited_chunk_ids"), hits)

    if supported is False or not hits or not answer:
        return {
            "answer": REFUSAL_ANSWER if not answer or supported is False else answer,
            "cited_chunk_ids": [],
            "supported": False,
        }

    if not cited:
        return {
            "answer": REFUSAL_ANSWER,
            "cited_chunk_ids": [],
            "supported": False,
        }

    return {
        "answer": answer,
        "cited_chunk_ids": cited,
        "supported": True,
    }


def generate_answer(question, hits, model=None, client=None):
    model_name = model or generation_model()
    if client is None:
        client = OpenAI()

    response = client.chat.completions.create(
        model=model_name,
        messages=build_messages(question, hits),
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    payload = parse_model_json(content)
    return normalize_result(payload, hits)


def answer_question(question, access, client=None):
    candidates = retrieve(question, access, top_k=CANDIDATE_K)
    hits = rerank(question, candidates, top_k=TOP_K)
    result = generate_answer(question, hits, client=client)
    result["hits"] = hits
    return result


def print_answer(result):
    print(f"Answer: {result['answer']}")
    if result["cited_chunk_ids"]:
        print("Cited chunk ids: " + ", ".join(result["cited_chunk_ids"]))
    else:
        print("Cited chunk ids: none")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Answer a question from retrieved passages with citations"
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

    try:
        generation_model()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        result = answer_question(question, args.access)
    except OpenAIError as exc:
        detail = str(exc).splitlines()[0].strip()
        if len(detail) > 240:
            detail = detail[:240]
        print(f"error: generation request failed: {detail}", file=sys.stderr)
        return 1
    except (json.JSONDecodeError, ValueError, KeyError, IndexError) as exc:
        print(f"error: generation response was not usable: {exc}", file=sys.stderr)
        return 1

    print_answer(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
