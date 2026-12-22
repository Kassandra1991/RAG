# Learning RAG on QASPER

A learning Retrieval-Augmented Generation case on the QASPER dataset, prepared for interview use. The goal is to complete the full path: ingest, cleaning, chunking, embeddings, loading into a database, retrieval, rerank, an LLM answer with citations, and eval.

Corpus preparation on the `dev` split is ready: ingest, cleaning, and token chunking. Embeddings for the `dev` fixed 256/32 chunks are computed and saved locally. Those chunks and embeddings are loaded into pgvector.

## Data

Raw QASPER v0.3 splits live in `data/raw/`:

- `qasper-train-v0.3.json`
- `qasper-dev-v0.3.json`
- `qasper-test-v0.3.json`

In each file the key is a paper identifier and the value holds `title`, `abstract`, `full_text`, `qas`, and `figures_and_tables`. Questions in `qas` include annotator gold answers and evidence: paragraphs, tables, or figures the answer relies on. An answer also has the fields `unanswerable`, `extractive_spans`, `yes_no`, `free_form_answer`, and `highlighted_evidence`.

Dataset descriptions (`train/README.md`, `test/README-test.md`) and the official evaluator `test/qasper_evaluator.py` (Answer F1 and Evidence F1) sit next to the data. The evaluator is not yet connected to the project pipeline.

## Pipeline

Intended stages:

1. **Ingest** — read the JSON split and collect documents and questions. A document is the abstract or a non-empty `full_text` paragraph.
2. **Cleaning** — clean text before chunking: `strip` the abstract, paragraph, and section name, collapse spaces and internal line breaks, replace the markers `BIBREF` / `TABREF` / `FIGREF` with `[citation]` / `[table]` / `[figure]`, and drop documents shorter than 20 tokens of `BAAI/bge-base-en-v1.5`. Figure and table captions are kept when the caption text appears in the evidence of questions from the same paper. A caption shorter than 20 tokens is kept.
3. **Chunking** — the paragraph strategy leaves a document as one chunk; the fixed strategy splits by `BAAI/bge-base-en-v1.5` tokens, by default 256 tokens with overlap 32. Chunks shorter than 20 tokens are dropped, except captions.
4. **Embeddings** — chunk vectors from `BAAI/bge-base-en-v1.5`. Computed for the `dev` fixed 256/32 chunks and saved locally in `data/embeddings/dev_fixed_tokens_256_32.json`.
5. **Load into the database** — write vectors and metadata to pgvector running in Docker. Done for the `dev` fixed 256/32 chunks: 13232 rows.
6. **Retrieval** — find relevant chunks for a question. Not done yet.
7. **Rerank** — rerank candidates with `BAAI/bge-reranker-base`. Not done yet.
8. **LLM answer** — generate an answer from the retrieved context with citations. Not done yet.

## Decisions

- **Fixed 256/32.** One chunking strategy for the first retrieval run: fixed windows of 256 `BAAI/bge-base-en-v1.5` tokens with overlap 32. A chunk of 256 tokens stays under the model limit of 512. Overlap 32 keeps boundary context across adjacent windows.
- **`normalize_embeddings=True`.** Each embedding is scaled to a unit vector, so cosine search compares direction.
- **JSON with `chunk_id`.** Each saved record holds `chunk_id` and `embedding`, which is easy to inspect. An `.npy` file can come later for the database.
- **Batch size 32.** Encoding uses batches of 32 as a laptop memory tradeoff.
- **Model.** Embeddings use `BAAI/bge-base-en-v1.5`. Each vector has dimension 768.

## Cleaning result on dev

The figures come from `data/processed/dev_documents.json`, `data/processed/dev_documents_cleaned.json`, `data/processed/dev_questions.json`, `data/chunks/dev_paragraph_0_0.json`, and `data/chunks/dev_fixed_tokens_256_32.json`. Tokens were counted with the `BAAI/bge-base-en-v1.5` tokenizer without special tokens. The summary is in `artifacts/cleaning_dev.json`.

| Measured | Before cleaning | After cleaning |
|---|---:|---:|
| Documents | 13547 | 12617 |
| Characters | 6583747 | 6587191 |
| BGE tokens | 1455780 | 1436541 |

After ingest there were 13547 documents. Cleaning dropped 1103 documents: after `clean_text` they were all shorter than 20 tokens. This run has no other reason for dropping ingest documents. Of the original documents, 12444 remained. Cleaning then added 173 captions that appear in evidence; 1756 captions were skipped. After cleaning the corpus has 12617 documents. Questions: 1005.

Preparation reduced context volume in model tokens: 1455780 → 1436541. The character total rose slightly because replacing the markers `BIBREF` / `TABREF` / `FIGREF` lengthens the string and captions were added to the corpus. `artifacts/cleaning_dev.json` records that difference.

Chunks on the cleaned documents:

- paragraph: 12617 chunks in `data/chunks/dev_paragraph_0_0.json`
- fixed, 256 tokens, overlap 32: 13232 chunks in `data/chunks/dev_fixed_tokens_256_32.json`

## Evaluation

Planned metrics that have not been computed yet:

- Recall@K
- Precision@K
- MRR
- answer correctness
- faithfulness / groundedness
- citation accuracy

The official QASPER evaluator is in the project and is not connected yet. There are no retrieval or generation metric tables and no saved predictions. `experiments/` is empty. `artifacts/` holds the cleaning summary `cleaning_dev.json` and the timing summary `timings_dev.json`.

## Stack

Chosen stack:

- Python
- Docker
- pgvector
- embeddings: `BAAI/bge-base-en-v1.5`
- reranker: `BAAI/bge-reranker-base`
- LLM: the generation model comes from the OpenAI setting already used in other projects on this machine. The model identifier is not fixed in this repository.

`requirements.txt` lists `sentence-transformers`, `openai`, `python-dotenv`, `psycopg[binary]`, `pgvector`, and `numpy`. `Dockerfile` is empty. `src/embeddings.py` encodes the `dev` fixed 256/32 chunks with `sentence-transformers`. `docker-compose.yml` starts pgvector on host port 5434. `src/vector_store.py` loads the `dev` fixed 256/32 chunks and embeddings into the `chunks` table. Retrieval, generation, and eval do not yet run against these dependencies.

## How to run

From the project root, in the existing `.venv`:

```bash
python main.py
```

If `.venv` is not activated in the current shell, the same entry point runs as:

```bash
.venv/bin/python main.py
```

`main.py` processes the `dev` split: ingest, cleaning, then chunking. It prints the document count before and after cleaning, how many captions were kept and skipped, the question count, the chunk count per strategy, and the duration of ingest, cleaning, and chunking.

Embeddings for the `dev` fixed 256/32 chunks run separately:

```bash
.venv/bin/python src/embeddings.py
```

That script reads `data/chunks/dev_fixed_tokens_256_32.json`, encodes each chunk with `BAAI/bge-base-en-v1.5`, and writes the local output `data/embeddings/dev_fixed_tokens_256_32.json`. It prints the embeddings duration.

Start pgvector and load the `dev` fixed 256/32 rows:

```bash
docker compose up -d
.venv/bin/python src/vector_store.py
```

`docker-compose.yml` publishes Postgres on host port 5434. The loader reads `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` from `.env`, inserts each chunk with its embedding, and prints the row count and load duration.

Outputs:

- `data/processed/dev_documents.json` — documents after ingest
- `data/processed/dev_documents_cleaned.json` — documents after cleaning
- `data/processed/dev_questions.json` — questions
- `data/chunks/dev_paragraph_0_0.json` — paragraph chunks
- `data/chunks/dev_fixed_tokens_256_32.json` — token chunks 256/32
- `data/embeddings/dev_fixed_tokens_256_32.json` — local embeddings for the fixed 256/32 chunks; not committed
- `artifacts/cleaning_dev.json` — summary of the cleaning effect: documents, characters, and BGE tokens before and after, dropped short documents, captions, and chunk counts
- `artifacts/timings_dev.json` — `time.perf_counter` durations and object counts for the `dev` pipeline steps

Retrieval, generation, and eval still have no working command sequence. Those modules are empty.

## Timings

`time.perf_counter` measurements for the `dev` split are saved in `artifacts/timings_dev.json`. Rerun them from the project root:

```bash
.venv/bin/python timings.py
```

That command reruns ingest, cleaning, chunking, and embeddings, then loads vectors only if `src/vector_store.py` exists and Postgres accepts the connection. Each step prints its duration. This machine measured:

| Step | Seconds | Objects |
|---|---:|---:|
| ingest | 0.155528 | 13547 documents, 1005 questions |
| cleaning | 2.110393 | 12617 documents |
| chunking | 4.899957 | 25849 chunks |
| embeddings | 142.235813 | 13232 vectors |
| vector load | 20.390704 | 13232 rows |

## Status

On the `dev` split, `main.py` currently runs:

- ingest — `src/ingestion.py` collects the abstract and non-empty `full_text` paragraphs, and saves questions together with the raw answer objects;
- cleaning — `src/cleaning.py` cleans text and adds captions that appear in evidence;
- chunking — `src/chunking.py` writes paragraph chunks and token chunks 256/32.

`src/embeddings.py` computes embeddings for the `dev` fixed 256/32 chunks and saves them locally in `data/embeddings/dev_fixed_tokens_256_32.json`. `data/embeddings` is local output and is not committed.

`src/vector_store.py` loads those chunks and embeddings into pgvector. The `dev` load wrote 13232 rows.

Empty files: `src/retrieval.py`, `src/hybrid_search.py`, `src/reranking.py`, `src/query_processing.py`, `src/generation.py`, `src/init.py`, `api.py`, `dashboard.py`, and every file in `evaluation/`.

Embeddings for `dev` fixed 256/32 are computed and saved locally, and they are loaded into pgvector. Retrieval, generation, and eval are still not done. Retrieval and generation metrics have not been computed.
