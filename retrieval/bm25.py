from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase tokens."""
    return text.lower().split()


def build_bm25_index(documents: list[dict]) -> BM25Okapi:
    """Build a BM25 index from documents."""

    tokenized_documents = [tokenize(document["text"]) for document in documents]

    return BM25Okapi(tokenized_documents)


def search_bm25(
    index: BM25Okapi,
    documents: list[dict],
    query: str,
    top_k: int = 2,
) -> list[dict]:
    """Search documents using BM25 keyword retrieval."""

    # Validate top_k
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    # Validate query
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    # Tokenize query
    query_tokens = tokenize(query)

    # Calculate BM25 scores
    scores = index.get_scores(query_tokens)

    # Rank documents by score
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    # Exclude documents with zero or negative scores

    results = [
        {
            **document,
            "score": float(score),
        }
        for document, score in ranked_results
    ]

    # Return empty results if every document has zero relevance
    if not any(score != 0 for score in scores):
        return []

    return results[:top_k]
