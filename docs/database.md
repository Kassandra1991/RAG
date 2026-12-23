# Database

Schema, version marking, access demo, and search-check results for the QASPER `dev` store. Staged update, atomic switch, rollback, idempotent ingest, and question retrieval are not implemented as code yet.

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

The schema is for this document lifecycle. These operations are not implemented as code yet.

- A staged update prepares a new version.
- An atomic switch changes the active version in one operation.
- Rollback returns to the previous version.
- Idempotency uses `ingest_events`, so the same `event_id` does not create duplicates.

Search requires `status` `active`. Staging and retired versions are not searchable.

## Access rules

The caller access level is separate from the question text. A public caller sees only `access_level` `public`. An internal caller may see `public` and `internal`. Search must also require `status` `active`.

## Access demo

Papers `1503.00841`, `1601.02403`, and `1603.01514` were set to `internal`. Counts: internal 3, public 278. All 281 versions are still `active`.

## Search check

A search check used the embedding of the first chunk of `1503.00841` and cosine distance `<=>`, with `LIMIT 5` and `status` `active`. This was a database query. Question retrieval is not implemented as code yet.

- Unfiltered: top hit `1503.00841` internal, distance 0.
- Public filter: that paper was removed. The first public hit was `1712.00991`, distance about 0.184.
