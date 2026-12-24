def rerank_documents(
    query: str,
    documents: list[dict],
    reranker,
    top_k: int = 5,
) -> list[dict]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if not isinstance(documents, list):
        raise ValueError("Documents must be a list")

    if not documents:
        return []

    if not all(
        isinstance(document, dict)
        and isinstance(document.get("text"), str)
        and document["text"].strip()
        for document in documents
    ):
        raise ValueError("Every document must contain non-empty text")

    texts = [
        document["text"]
        for document in documents
    ]

    pairs = [
        (query, text)
        for text in texts
    ]

    scores = reranker.predict(pairs)

    if len(scores) != len(documents):
        raise ValueError("Number of scores must match number of documents")

    results = [
        {
            **document,
            "rerank_score": float(score),
        }
        for document, score in zip(documents, scores)
    ]

    ranked_results = sorted(
        results,
        key=lambda document: document["rerank_score"],
        reverse=True,
    )

    return ranked_results[:top_k]