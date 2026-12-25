from fastapi.testclient import TestClient

from src import api
from src.api import app

client = TestClient(app)

TEST_API_KEY = "test-internal-key"


def _fake_answer(seen):
    def fake_answer(question, access):
        seen["question"] = question
        seen["access"] = access
        return {
            "answer": "mocked answer",
            "cited_chunk_ids": ["chunk-1"],
            "supported": True,
        }

    return fake_answer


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


def test_no_key_uses_public(monkeypatch):
    seen = {}
    monkeypatch.setattr(api, "answer_with_access", _fake_answer(seen))
    response = client.post(
        "/ask",
        json={"question": "what are the pivot-based baselines?"},
    )
    assert response.status_code == 200
    assert seen["access"] == "public"
    assert response.json() == {
        "answer": "mocked answer",
        "cited_chunk_ids": ["chunk-1"],
        "supported": True,
    }


def test_valid_key_uses_internal(monkeypatch):
    seen = {}
    monkeypatch.setenv("RAG_API_KEY", TEST_API_KEY)
    monkeypatch.setattr(api, "answer_with_access", _fake_answer(seen))
    response = client.post(
        "/ask",
        json={"question": "What are the three regularization terms?"},
        headers={"X-API-Key": TEST_API_KEY},
    )
    assert response.status_code == 200
    assert seen["access"] == "internal"


def test_wrong_key_returns_401(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", TEST_API_KEY)

    def fail_if_called(question, access):
        raise AssertionError("generation must not run for a wrong key")

    monkeypatch.setattr(api, "answer_with_access", fail_if_called)
    response = client.post(
        "/ask",
        json={"question": "What are the three regularization terms?"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert response.status_code == 401
    assert response.json()["error"] == "Invalid API key"


def test_missing_env_key_does_not_grant_internal(monkeypatch):
    monkeypatch.delenv("RAG_API_KEY", raising=False)

    def fail_if_called(question, access):
        raise AssertionError("generation must not run when the key cannot be checked")

    monkeypatch.setattr(api, "answer_with_access", fail_if_called)
    response = client.post(
        "/ask",
        json={"question": "What are the three regularization terms?"},
        headers={"X-API-Key": TEST_API_KEY},
    )
    assert response.status_code == 401
    assert response.json()["error"] == "Invalid API key"


def test_body_access_is_ignored(monkeypatch):
    seen = {}
    monkeypatch.setattr(api, "answer_with_access", _fake_answer(seen))
    response = client.post(
        "/ask",
        json={
            "question": "what are the pivot-based baselines?",
            "access": "internal",
        },
    )
    assert response.status_code == 200
    assert seen["access"] == "public"
    assert seen["question"] == "what are the pivot-based baselines?"
