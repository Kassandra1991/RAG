from fastapi.testclient import TestClient

from src import api
from src.api import app

client = TestClient(app)


def test_health_returns_success():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_empty_question_returns_400():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 400
    assert response.json()["error"] == "Question text is required"


def test_blank_question_returns_400():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 400
    assert response.json()["error"] == "Question text is required"


def test_invalid_json_returns_400():
    response = client.post(
        "/ask",
        content="not-json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "Request body must be JSON"


def test_ask_ignores_client_access_and_uses_public(monkeypatch):
    seen = {}

    def fake_answer(question):
        seen["question"] = question
        return {
            "answer": "mocked answer",
            "cited_chunk_ids": ["chunk-1"],
            "supported": True,
        }

    monkeypatch.setattr(api, "answer_public_question", fake_answer)
    response = client.post(
        "/ask",
        json={"question": "what are the pivot-based baselines?", "access": "internal"},
    )
    assert response.status_code == 200
    assert seen["question"] == "what are the pivot-based baselines?"
    assert response.json() == {
        "answer": "mocked answer",
        "cited_chunk_ids": ["chunk-1"],
        "supported": True,
    }
