from sentence_transformers import CrossEncoder

RERANKER_NAME = "BAAI/bge-reranker-base"
TOP_K = 5


def load_reranker(model=None):
    if model is None:
        return CrossEncoder(RERANKER_NAME)
    return model


def rerank(question, hits, top_k=TOP_K, model=None):
    if not hits:
        return []

    model = load_reranker(model)
    pairs = [(question, hit["text"]) for hit in hits]
    scores = model.predict(pairs, show_progress_bar=False)

    ranked = []
    for hit, score in zip(hits, scores):
        item = dict(hit)
        item["score"] = float(score)
        ranked.append(item)

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]
