"""Rewrite a question into a clearer search query before retrieval."""

from __future__ import annotations

import json
import time
from pathlib import Path

from openai import OpenAI, OpenAIError

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "artifacts" / "query_rewrites_dev_public.json"
REWRITE_ATTEMPTS = 3
_CACHE = {}
_CACHE_LOADED = False


def _load_cache():
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    if not CACHE_PATH.exists():
        return
    try:
        payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                _CACHE[key] = value


def _save_cache():
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(_CACHE, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def rewrite_messages(question):
    system = (
        "You rewrite a question into a clearer search query for finding passages "
        "in scientific papers. Keep the original meaning, names, numbers, and "
        "technical terms. Do not answer the question. Do not add facts that are "
        "not in the question. Return a JSON object with key query."
    )
    user = f"Question:\n{question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def rewrite_query(question, model=None, client=None):
    text = (question or "").strip()
    if not text:
        return text
    _load_cache()
    cached = _CACHE.get(text)
    if cached is not None:
        return cached

    from src.generation import generation_model, parse_model_json

    model_name = model or generation_model()
    if client is None:
        client = OpenAI()

    last_error = None
    for attempt in range(1, REWRITE_ATTEMPTS + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=rewrite_messages(text),
                response_format={"type": "json_object"},
            )
            payload = parse_model_json(response.choices[0].message.content)
            query = str(payload.get("query") or "").strip()
            if not query:
                query = text
            _CACHE[text] = query
            _save_cache()
            return query
        except (OpenAIError, json.JSONDecodeError, ValueError, KeyError, IndexError) as exc:
            last_error = exc
            if attempt < REWRITE_ATTEMPTS:
                time.sleep(2 ** (attempt - 1))

    detail = str(last_error).splitlines()[0].strip() if last_error else "rewrite failed"
    if len(detail) > 240:
        detail = detail[:240]
    raise RuntimeError(f"query rewrite failed: {detail}")
