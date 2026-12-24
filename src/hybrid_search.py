"""Hybrid retrieval: vector search plus keyword match, with access filtering."""

from pgvector.psycopg import register_vector

RRF_K = 60
KEYWORD_CONFIG = "english"


def keyword_query_sql():
    # OR the question terms so a long question can still match a chunk.
    return f"replace(plainto_tsquery('{KEYWORD_CONFIG}', %s)::text, ' & ', ' | ')::tsquery"


def reciprocal_rank_fusion(rankings, top_k, rrf_k=RRF_K):
    scores = {}
    hits_by_id = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if chunk_id not in hits_by_id:
                hits_by_id[chunk_id] = dict(hit)
            else:
                merged = hits_by_id[chunk_id]
                if merged.get("distance") is None and hit.get("distance") is not None:
                    merged["distance"] = hit["distance"]
                if hit.get("keyword_score") is not None:
                    merged["keyword_score"] = hit["keyword_score"]
    ordered = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    fused = []
    for chunk_id in ordered[:top_k]:
        item = hits_by_id[chunk_id]
        item["hybrid_score"] = scores[chunk_id]
        fused.append(item)
    return fused


def keyword_retrieve(
    question,
    access,
    top_k,
    embedding,
    connect,
    hit_from_row,
    levels,
    embedding_sql="c.embedding",
    embedding_join="",
    paper_id=None,
):
    query_sql = keyword_query_sql()
    paper_filter = "AND c.paper_id = %s" if paper_id else ""
    params = [embedding, question, levels]
    if paper_id:
        params.append(paper_id)
    params.extend([question, embedding, top_k])
    with connect() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT
                    c.paper_id,
                    dv.access_level,
                    c.chunk_id,
                    {embedding_sql} <=> %s AS distance,
                    c.text,
                    ts_rank(
                        to_tsvector('{KEYWORD_CONFIG}', c.text),
                        {query_sql}
                    ) AS keyword_score
                FROM chunks AS c
                {embedding_join}
                INNER JOIN document_versions AS dv
                    ON dv.paper_id = c.paper_id
                   AND dv.version = c.version
                WHERE dv.status = 'active'
                  AND dv.access_level = ANY(%s)
                  {paper_filter}
                  AND to_tsvector('{KEYWORD_CONFIG}', c.text) @@ {query_sql}
                ORDER BY keyword_score DESC, {embedding_sql} <=> %s
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

    hits = []
    for paper_id, access_level, chunk_id, distance, text, keyword_score in rows:
        hit = hit_from_row(paper_id, access_level, chunk_id, distance, text)
        hit["keyword_score"] = float(keyword_score)
        hits.append(hit)
    return hits
