# Database

Schema, version marking, access demo, search-check results, question retrieval, rerank, cited answers, the local chat, and the document-replacement demo for the QASPER `dev` store.

## Connection

The database was restarted with `docker compose up -d`. Postgres is published on host port 5434. Connection settings come from `.env`. Their names are listed in the README. Their values are not documented here.

## chunks

After the restart, table `chunks` held 13232 rows from 281 papers. Columns were `chunk_id`, `document_id`, `paper_id`, `section`, `text`, and `embedding vector(768)`. No `CREATE TABLE` lived in the repository before this schema step.

`chunks` then gained `version integer NOT NULL DEFAULT 1`.

## document_versions

Table `document_versions` has columns `paper_id`, `version`, `status` (`staging` | `active` | `retired`), `access_level` (`public` | `internal`), `content_hash`, and `created_at`. The primary key is `paper_id` + `version`. Unique index `document_versions_one_active` allows one paper at most one active version.

## ingest_events

Table `ingest_events` has `event_id` as the primary key, plus `paper_id`, `version`, and `processed_at`.

## Version 1 marking

The current load was marked without re-embedding:

- 281 `document_versions` rows, version 1, status `active`, `content_hash` `legacy-v1`
- 281 `ingest_events` with `event_id` `legacy-load:<paper_id>`
- all 13232 chunks version 1
- zero chunks with null `paper_id`

## Document lifecycle

The schema supports this document lifecycle. The operations are implemented in `src/document_lifecycle.py`.

- A staged update prepares a new version.
- An atomic switch changes the active version in one operation.
- Rollback returns to the previous version.
- Idempotency uses `ingest_events`, so the same `event_id` does not create duplicates.

Search requires `status` `active`. Staging and retired versions are not searchable.

### Replacement demo

The live run used public paper `1912.01214` and event id `demo-staged-update:1912.01214:v2`. The replacement keeps that paper’s cleaned text, the same 256/32 chunking, and the same embedding model. Each document is prefixed with `REPLACEMENT DEMO VERSION 2.` so the new chunks are visible in search. New chunk ids add the suffix `_v2`, because `chunk_id` is the primary key. The new version has a content hash. Embeddings use `BAAI/bge-base-en-v1.5`, raw chunk text, batch size 32, and `normalize_embeddings=True`. Document chunks get no query prefix.

```bash
.venv/bin/python src/retrieval.py "what are the pivot-based baselines?" --access public
.venv/bin/python src/document_lifecycle.py stage --paper-id 1912.01214 --event-id demo-staged-update:1912.01214:v2
.venv/bin/python src/document_lifecycle.py stage --paper-id 1912.01214 --event-id demo-staged-update:1912.01214:v2
.venv/bin/python src/document_lifecycle.py switch --paper-id 1912.01214
.venv/bin/python src/document_lifecycle.py rollback --paper-id 1912.01214
.venv/bin/python src/document_lifecycle.py cleanup --paper-id 1912.01214 --event-id demo-staged-update:1912.01214:v2
```

The second `stage` command is the idempotency check. The search snapshots below were recorded before rerank, when the CLI returned hits by distance.

Before staging, the paper had 51 chunks, version 1, status active. The store held 13232 chunks and 281 events. Search for `what are the pivot-based baselines?` with `--access public` returned `1912.01214_10_0_chunk_0` at distance 0.247605 and `1912.01214_1_1_chunk_0` at distance 0.280051. Both previews were the original paper text.

A staged update wrote version 2 with status `staging` and 51 new chunks. Version 1 stayed active. The store held 13283 chunks and 282 events. Search ignored all 51 version-2 chunks and matched the result from before staging.

Replaying the same `stage` command printed `Idempotent replay: event already processed`. Chunks stayed at 13283, events stayed at 282, and the paper still had 51 version-2 chunks.

The atomic switch retired version 1 and activated version 2 in one transaction. The unique active-version rule held. Search returned `1912.01214_10_0_chunk_0_v2` at distance 0.275121 and `1912.01214_1_1_chunk_0_v2` at distance 0.279859. Both previews started with `REPLACEMENT DEMO VERSION 2.`

Rollback returned version 1 to active and retired version 2 in one transaction. Search matched the result from before the switch.

Cleanup deleted the 51 demo chunks, the version-2 row, and the demo event. The store returned to 13232 version-1 chunks with version 1 active. All 281 papers were version 1 and active. The three internal papers were unchanged. No staging row remained. The final search matched the result from before the demo.

## Access rules

The caller access level is separate from the question text. A public caller sees only `access_level` `public`. An internal caller may see `public` and `internal`. Search must also require `status` `active`.

## Access demo

Papers `1503.00841`, `1601.02403`, and `1603.01514` were set to `internal`. Counts: internal 3, public 278. All 281 versions are still `active`.

## Search check

A search check used the embedding of the first chunk of `1503.00841` and cosine distance `<=>`, with `LIMIT 5` and `status` `active`. This was a database query, before question retrieval existed as code.

- Unfiltered: top hit `1503.00841` internal, distance 0.
- Public filter: that paper was removed. The first public hit was `1712.00991`, distance about 0.184.

## Question retrieval

Question retrieval is implemented in `src/retrieval.py`. The function `retrieve` encodes the question with `BAAI/bge-base-en-v1.5` and `normalize_embeddings=True`. Only the question gets the prefix `Represent this sentence for searching relevant passages:`. Stored document embeddings are left as they were loaded. Search joins `chunks` to `document_versions`, keeps `status` `active`, and ranks with cosine distance `<=>`. The caller access level is a separate `--access` argument. A public caller sees only `public`. An internal caller sees `public` and `internal`. The CLI default is `public`. Any other `--access` value exits with an error. The runs below were recorded before rerank, when the CLI returned 5 hits by distance. Default K stays 5.

```bash
.venv/bin/python src/retrieval.py "What are the three regularization terms?" --access public
.venv/bin/python src/retrieval.py "What are the three regularization terms?" --access internal
```

### Runs

`What are the three regularization terms?` with `--access public`: 5 public hits. The first hit was `1604.05372`, distance 0.301649. Paper `1503.00841` was absent.

The same question with `--access internal`: the first three hits were internal paper `1503.00841`, distances 0.267010, 0.276473, and 0.290510. Hits 4 and 5 were public papers `1604.05372` and `1910.08293`.

`which multilingual approaches do they compare with?` from public paper `1912.01214`: public and internal returned the same five public hits (`1809.01541`, `2004.04721`, `1903.11283`, `1907.03060`, `1911.07555`). Paper `1912.01214` was not in the top 5. This is a retrieval-quality miss. Access filtering returned only public hits, and the public and internal lists matched.

`--access admin`: `error: --access must be public or internal`, exit 2.

Empty question: `error: question text is required`, exit 2.

The document-replacement demo is recorded above. After cleanup, the store holds 13232 version-1 chunks with version 1 active. Default K stays 5.

## Rerank

Rerank is implemented in `src/reranking.py`. The question CLI in `src/retrieval.py` retrieves 20 active chunks the caller may see, reranks those question-passage pairs with `BAAI/bge-reranker-base`, and prints the top 5 with `paper_id`, `access_level`, `chunk_id`, the rerank score, and a text preview. The retrieval-only path remains `retrieve`. Search still requires `status` `active`. A public caller still sees only `public`. An internal caller still sees `public` and `internal`.

```bash
.venv/bin/python src/retrieval.py "What are the three regularization terms?" --access public
.venv/bin/python src/retrieval.py "What are the three regularization terms?" --access internal
.venv/bin/python src/retrieval.py "what are the pivot-based baselines?" --access public
```

### Runs

`What are the three regularization terms?` with `--access public`: all five hits are public and paper `1503.00841` is absent. The first hit is public paper `1904.03288`, score 0.997412.

The same question with `--access internal`: paper `1503.00841` is back, at ranks 2 and 5. The first hit is still public paper `1904.03288`.

`what are the pivot-based baselines?` with `--access public`. Retrieval alone returned these five, by distance: `1912.01214_10_0_chunk_0` 0.247605, `1912.01214_1_1_chunk_0` 0.280051, `1907.03060_5_4_chunk_0` 0.317006, `1910.09982_28_0_chunk_0` 0.318033, and `1909.00512_10_1_chunk_0` 0.333614. After rerank: `1912.01214_10_0_chunk_0` 0.811916, `1912.01214_1_1_chunk_0` 0.356707, `1907.03060_5_4_chunk_0` 0.020728, `1907.03060_5_0_chunk_0` 0.015875, and `1909.00512_10_1_chunk_0` 0.010157. The fourth retrieval hit, `1910.09982_28_0_chunk_0`, left the top 5. `1907.03060_5_0_chunk_0` moved up from retrieval rank 19.

`--access admin` and an empty question still exit with code 2. Default K stays 5.

## Generation

Cited answers are implemented in `src/generation.py`. The command retrieves 20 active chunks the caller may see, reranks them with `BAAI/bge-reranker-base`, and gives `gpt-6-luna` only the top 5. The answer cites the passages it uses by chunk id. If the five passages do not support an answer, the model says so and does not invent one. A public caller still sees only `public`. An internal caller still sees `public` and `internal`. `--access` defaults to `public`. Invalid access and an empty question exit with code 2.

```bash
.venv/bin/python src/generation.py "What are the three regularization terms?" --access public
.venv/bin/python src/generation.py "What are the three regularization terms?" --access internal
.venv/bin/python src/generation.py "what are the pivot-based baselines?" --access public
.venv/bin/python src/generation.py "How many moons does Jupiter have?" --access public
```

### Runs

`What are the three regularization terms?` with `--access public` refused: `The passages do not support an answer to this question.` Cited chunk ids: none. Public did not cite paper `1503.00841`.

The same question with `--access internal` answered from internal paper `1503.00841`: the three regularization terms are a term associated with neutral features, a maximum-entropy-of-class-distribution term, and a KL-divergence term between the reference and predicted class distributions. Cited chunk ids: `1503.00841_0_5_chunk_0`.

`what are the pivot-based baselines?` with `--access public` answered that the pivot-based baselines are pivoting, which translates from the source language to a pivot language and then to the target, and pivot-synthetic, which trains a source-to-target model using pseudo-data generated from source–pivot or pivot–target parallel data. Cited chunk ids: `1912.01214_1_1_chunk_0`.

`How many moons does Jupiter have?` with `--access public` refused: `The passages do not support an answer to this question.` Cited chunk ids: none.

`--access admin`: `error: --access must be public or internal`, exit 2.

Empty question: `error: question text is required`, exit 2.

## Local chat

The local chat is `src/chat.py` and `src/chat.html`. Start it with `.venv/bin/python src/chat.py` and open `http://localhost:8765/`. The server listens on `127.0.0.1` and `::1`. The page has one question box, a Send control, and an access choice of `public` or `internal`, default `public`. It calls the same retrieve, rerank, and generate path, then shows the answer and the cited chunk ids. An empty question is rejected.

A public page request for `what are the pivot-based baselines?` returned an answer and cited `1912.01214_1_1_chunk_0`.
