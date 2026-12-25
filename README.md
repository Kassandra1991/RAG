# Learning RAG on QASPER

A learning Retrieval-Augmented Generation case on the QASPER dataset, prepared for interview use. The goal is to complete the full path: ingest, cleaning, chunking, embeddings, loading into a database, retrieval, rerank, an LLM answer with citations, and eval.

On the `dev` split, ingest, cleaning, token chunking, embeddings, the database load, question retrieval, rerank, the document-replacement lifecycle, cited answers, the local chat, the FastAPI endpoints, and the first evaluation run are done. The store records document versions, status, and access level. Schema, access rules, retrieval, rerank, generation, chat, and the replacement demo are in [docs/database.md](docs/database.md). The first evaluation run is in [docs/evaluation.md](docs/evaluation.md).

## Data

Raw QASPER v0.3 splits live in `data/raw/`: `qasper-train-v0.3.json`, `qasper-dev-v0.3.json`, and `qasper-test-v0.3.json`. Each paper holds `title`, `abstract`, `full_text`, `qas`, and `figures_and_tables`. Dataset descriptions (`train/README.md`, `test/README-test.md`) and the official evaluator `test/qasper_evaluator.py` sit next to the data. The evaluator is not connected to the pipeline yet.

## Pipeline

1. **Ingest** — done. Read the JSON split and collect documents and questions.
2. **Cleaning** — done. Clean text, replace `BIBREF` / `TABREF` / `FIGREF`, drop documents shorter than 20 `BAAI/bge-base-en-v1.5` tokens, and keep evidence captions.
3. **Chunking** — done. Paragraph chunks, and fixed windows of 256 tokens with overlap 32.
4. **Embeddings** — done for the `dev` fixed 256/32 chunks. Model `BAAI/bge-base-en-v1.5`, raw chunk text, batch size 32, `normalize_embeddings=True`.
5. **Load into the database** — done for the `dev` fixed 256/32 chunks: 13232 rows from 281 papers. Versions, status, and access level are in [docs/database.md](docs/database.md).
6. **Retrieval** — done. Embedding search finds active chunks for the caller access level. Search rules and run results are in [docs/database.md](docs/database.md).
7. **Document replacement** — done. `src/document_lifecycle.py` stages a new version, switches it in, rolls it back, and skips a replayed `event_id`. Run details are in [docs/database.md](docs/database.md).
8. **Rerank** — done. The question command retrieves 20 active chunks, reranks them with `BAAI/bge-reranker-base`, and returns the top 5. Run details are in [docs/database.md](docs/database.md).
9. **LLM answer** — done. The question command retrieves 20 active chunks, reranks them, and answers from the top 5 with cited chunk ids. Model `gpt-6-luna`. Run details are in [docs/database.md](docs/database.md).
10. **Local chat** — done. `.venv/bin/python src/chat.py` serves `http://localhost:8765/`. The server listens on `127.0.0.1` and `::1`. The page stays in the repository.
11. **Evaluation** — done. The first evaluation run used `--access public`. Eval code is in `evaluation/`. Run details are in [docs/evaluation.md](docs/evaluation.md).
12. **FastAPI** — done. `GET /health` and `POST /ask` are in `src/api.py`. With no API key, `/ask` uses `public`. A valid `X-API-Key` uses `internal`. A wrong key returns 401. The client cannot choose access. API tests are in `tests/test_api.py`.

## Decisions

- **Fixed 256/32.** One chunking strategy for the first retrieval run: 256 `BAAI/bge-base-en-v1.5` tokens with overlap 32.
- **`normalize_embeddings=True`.** Cosine search compares unit-vector direction.
- **JSON with `chunk_id`.** Each saved embedding record holds `chunk_id` and `embedding`.
- **Batch size 32.** Encoding uses batches of 32 as a laptop memory tradeoff.
- **Model.** Embeddings use `BAAI/bge-base-en-v1.5`. Each vector has dimension 768.
- **Two access levels.** A document version is `public` or `internal`. See [docs/database.md](docs/database.md).
- **Current rows became version 1 active.** The existing load was marked without re-embedding.
- **Three papers marked internal for the demo.** See [docs/database.md](docs/database.md).
- **Retrieve 20, return 5.** The question command retrieves 20 candidates, reranks them, and returns the top 5.
- **Generation.** Answers use `gpt-6-luna` and cite chunk ids from those top 5 passages. The default prompt answers only from the passages and refuses otherwise.
- **BGE query prefix on the question only.** The prefix `Represent this sentence for searching relevant passages:` is added only to the question, not to stored documents.

## Cleaning result on dev

Headline numbers from `artifacts/cleaning_dev.json`: documents 13547 → 12617, BGE tokens 1455780 → 1436541, questions 1005, fixed 256/32 chunks 13232. The same file records characters, dropped short documents, and captions.

## Evaluation

The first evaluation run used `--access public`. Eval code is in `evaluation/`. Retrieval was measured on 927 `dev` questions that already have gold evidence, before and after rerank. Generation was measured on a fixed sample of 20 questions. Run details, including the 20 questions, are in [docs/evaluation.md](docs/evaluation.md).

| Retrieval, 927 questions | Before rerank | After rerank |
|---|---:|---:|
| Recall@5 | 0.1323 | 0.1386 |
| Precision@5 | 0.0498 | 0.0496 |
| MRR@5 | 0.1296 | 0.1181 |
| Recall@20 | 0.2344 | 0.2344 |

| Generation, sample of 20 | Value |
|---|---:|
| Answer correctness, token F1 | 0.0864 |
| Faithfulness | 0.9500 |
| Citation accuracy | 0.0533 |

A later comparison kept the first-run numbers above and measured hybrid `bge-base` after rerank on the same 927 public questions. Corpus-wide search is the default chat path. The paper-scoped run searched only the question's paper and left query rewrite off. `bge-large` and query rewrite did not beat hybrid `bge-base`, so those experiments stay off the default path. Details are in [docs/evaluation.md](docs/evaluation.md).

| After rerank, 927 questions | Corpus-wide hybrid `bge-base` | Paper-scoped hybrid `bge-base` |
|---|---:|---:|
| Recall@5 | 0.1493 | 0.4231 |
| Precision@5 | 0.0539 | 0.1569 |
| MRR@5 | 0.1187 | 0.3491 |
| Recall@20 | 0.2563 | 0.8276 |

Paper-scoped retries on the same 927 questions: `bge-large` after rerank Recall@5 0.4256, and query rewrite after rerank Recall@5 0.4282. On the fixed sample of 20, paper-scoped answers scored token F1 0.2113 with the earlier prompt and 0.2582 with the strict prompt. The strict prompt is now the default. Default chat search stays corpus-wide, with query rewrite off and `bge-base`. Details are in [docs/evaluation.md](docs/evaluation.md).

## Stack

Python, Docker, and pgvector. Embeddings: `BAAI/bge-base-en-v1.5`. Reranker: `BAAI/bge-reranker-base`. Generation: `gpt-6-luna`. `requirements.txt` lists `sentence-transformers`, `openai`, `python-dotenv`, `psycopg[binary]`, `pgvector`, `numpy`, `fastapi`, `uvicorn`, `pytest`, and `httpx`. Database notes are in [docs/database.md](docs/database.md).

## How to run

From the project root, in the existing `.venv`:

```bash
python main.py
```

If `.venv` is not activated:

```bash
.venv/bin/python main.py
```

`main.py` runs ingest, cleaning, and chunking on the `dev` split.

Embeddings:

```bash
.venv/bin/python src/embeddings.py
```

That script writes `data/embeddings/dev_fixed_tokens_256_32.json`.

Start pgvector and load the rows:

```bash
docker compose up -d
.venv/bin/python src/vector_store.py
```

The loader reads `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` from `.env`. Host port and schema are in [docs/database.md](docs/database.md).

Question retrieval and rerank:

```bash
.venv/bin/python src/retrieval.py "What are the three regularization terms?" --access public
```

`--access` is `public` or `internal`. The default is `public`. The command retrieves 20 candidates, reranks with `BAAI/bge-reranker-base`, and prints 5. Run details are in [docs/database.md](docs/database.md).

Cited answers:

```bash
.venv/bin/python src/generation.py "what are the pivot-based baselines?" --access public
```

The command uses the same retrieve-20, rerank, top-5 path, then answers with `gpt-6-luna` and prints cited chunk ids. Code is `src/generation.py`.

Evaluation:

```bash
.venv/bin/python evaluation/evaluate.py --access public
```

Eval code is in `evaluation/`. The first evaluation run used `--access public`. Run details are in [docs/evaluation.md](docs/evaluation.md).

Local chat:

```bash
.venv/bin/python src/chat.py
```

Open `http://localhost:8765/`. The server listens on `127.0.0.1` and `::1`. Code is `src/chat.py` and `src/chat.html`. Run details are in [docs/database.md](docs/database.md).

FastAPI:

```bash
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

`GET /health` returns `{"status": "ok"}`. `POST /ask` accepts JSON with `question` and returns `answer`, `cited_chunk_ids`, and `supported`. With no `X-API-Key` header, the server searches with access `public`. A valid `X-API-Key` lets the server use `internal`. A wrong key returns 401. An `access` field in the request body is ignored. An empty question and invalid JSON return 400. Code is `src/api.py`.

Send the internal key from the environment, without putting the value in the command history as a literal:

```bash
curl -sS -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -H "X-API-Key: ${RAG_API_KEY}" -d '{"question":"What are the three regularization terms?"}'
```

API tests:

```bash
.venv/bin/python -m pytest tests/test_api.py
```

These tests cover `/health`, an empty question, invalid JSON, public access with no key, internal access with a valid key, a wrong key, and an ignored body `access` field. They do not call OpenAI.

GitHub Actions runs `python -m pytest tests/test_api.py` on push to `main` and on pull requests.

App container:

```bash
docker build -t rag-api .
docker run --rm --name rag-api --network rag_default -p 8000:8000 --env-file .env -e POSTGRES_HOST=db -e POSTGRES_PORT=5432 rag-api
```

The image does not contain `.env`. Pass `OPENAI_API_KEY`, `OPENAI_MODEL`, `RAG_API_KEY`, and the Postgres settings at run time. `POSTGRES_HOST=db` and `POSTGRES_PORT=5432` reach the Compose database on the `rag_default` network. Keep that database running with `docker compose up -d`.

Document replacement:

```bash
.venv/bin/python src/document_lifecycle.py stage --paper-id 1912.01214 --event-id demo-staged-update:1912.01214:v2
.venv/bin/python src/document_lifecycle.py switch --paper-id 1912.01214
.venv/bin/python src/document_lifecycle.py rollback --paper-id 1912.01214
.venv/bin/python src/document_lifecycle.py cleanup --paper-id 1912.01214 --event-id demo-staged-update:1912.01214:v2
```

The lifecycle code is `src/document_lifecycle.py`. Replay the same `stage` command to check idempotency. `cleanup` returns the store to 13232 version-1 chunks with version 1 active. Demo details are in [docs/database.md](docs/database.md).

Outputs:

- `data/processed/dev_documents.json`, `data/processed/dev_documents_cleaned.json`, `data/processed/dev_questions.json`
- `data/chunks/dev_paragraph_0_0.json`, `data/chunks/dev_fixed_tokens_256_32.json`
- `data/embeddings/dev_fixed_tokens_256_32.json` — local embeddings; not committed
- `artifacts/cleaning_dev.json` — cleaning summary
- `artifacts/timings_dev.json` — `dev` step durations
- `artifacts/eval_dev_public.json` — first evaluation run, `--access public`

## Timings

`time.perf_counter` measurements for the `dev` split are in `artifacts/timings_dev.json`. Rerun them with `.venv/bin/python timings.py`. This machine measured:

| Step | Seconds | Objects |
|---|---:|---:|
| ingest | 0.155528 | 13547 documents, 1005 questions |
| cleaning | 2.110393 | 12617 documents |
| chunking | 4.899957 | 25849 chunks |
| embeddings | 142.235813 | 13232 vectors |
| vector load | 20.390704 | 13232 rows |

## Status

Done on `dev`: ingest, cleaning, chunking, embeddings, the pgvector load, question retrieval, rerank, document replacement, cited answers, the local chat, the FastAPI endpoints, and the first evaluation run. The lifecycle code is `src/document_lifecycle.py`. Rerank code is `src/reranking.py`. Generation code is `src/generation.py`. Chat code is `src/chat.py` and `src/chat.html`. API code is `src/api.py`. API tests are in `tests/test_api.py`. Eval code is in `evaluation/`. Details are in [docs/database.md](docs/database.md). The first evaluation run used `--access public`. Retrieval metrics cover 927 questions before and after rerank. Generation metrics cover a fixed sample of 20 questions. Run details are in [docs/evaluation.md](docs/evaluation.md). Default K stays 5.
