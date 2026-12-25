import hmac
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

API_KEY_HEADER = "X-API-Key"
API_KEY_ENV = "RAG_API_KEY"

app = FastAPI(title="RAG API")


class AskRequest(BaseModel):
    question: str = Field(...)

    @field_validator("question")
    @classmethod
    def question_must_have_text(cls, value):
        text = (value or "").strip()
        if not text:
            raise ValueError("Question text is required")
        return text


class AskResponse(BaseModel):
    answer: str
    cited_chunk_ids: list[str]
    supported: bool


class HealthResponse(BaseModel):
    status: str


def answer_with_access(question, access):
    from src.generation import answer_question

    return answer_question(question, access)


def resolve_access(request: Request):
    if API_KEY_HEADER not in request.headers:
        return "public"

    presented = request.headers.get(API_KEY_HEADER) or ""
    expected = (os.environ.get(API_KEY_ENV) or "").strip()
    if not expected or not hmac.compare_digest(presented, expected):
        return None
    return "internal"


def _error_message(exc):
    errors = exc.errors()
    if not errors:
        return "Request body must be JSON"
    first = errors[0]
    err_type = first.get("type") or ""
    if err_type in ("json_invalid", "json_type"):
        return "Request body must be JSON"
    message = str(first.get("msg") or "Invalid request")
    prefix = "Value error, "
    if message.startswith(prefix):
        message = message[len(prefix) :]
    if "question" in (first.get("loc") or ()) and "required" in message.lower():
        return "Question text is required"
    if message == "Question text is required":
        return message
    if first.get("loc") == ("body", "question") and err_type == "missing":
        return "Question text is required"
    return message


@app.exception_handler(RequestValidationError)
async def request_validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": _error_message(exc)})


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request):
    access = resolve_access(request)
    if access is None:
        return JSONResponse(status_code=401, content={"error": "Invalid API key"})

    try:
        result = answer_with_access(payload.question, access)
    except Exception as exc:
        detail = str(exc).splitlines()[0].strip()
        if len(detail) > 240:
            detail = detail[:240]
        return JSONResponse(
            status_code=500,
            content={"error": "Answer generation failed: " + detail},
        )
    return AskResponse(
        answer=result["answer"],
        cited_chunk_ids=result["cited_chunk_ids"],
        supported=result["supported"],
    )
