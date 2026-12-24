def reciprocal_rank_fusion(
    bm25_results: list[dict],
    vector_results: list[dict],
    k: int = 60,
) -> list[dict]:

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")

    if not isinstance(bm25_results, list):
        raise ValueError("bm25_results must be a list")

    if not isinstance(vector_results, list):
        raise ValueError("vector_results must be a list")

    scores = {}
    documents = {}

    for results in (bm25_results, vector_results):

        seen_ids = set()

        for rank, document in enumerate(results, start=1):

            if not isinstance(document, dict):
                raise ValueError("Every result must be a dictionary")

            chunk_id = document.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Every result must have a valid chunk_id")

            if chunk_id in seen_ids:
                raise ValueError("Duplicate chunk_id found in results")

            seen_ids.add(chunk_id)

            if chunk_id not in scores:
                scores[chunk_id] = 0.0
                documents[chunk_id] = document

            scores[chunk_id] += 1 / (k + rank)

    ranked_results = sorted(
        scores,
        key=lambda chunk_id: scores[chunk_id],
        reverse=True,
    )

    return [
        {
            **documents[chunk_id],
            "rrf_score": float(scores[chunk_id]),
        }
        for chunk_id in ranked_results
    ]