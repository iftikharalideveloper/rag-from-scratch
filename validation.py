from schemas import RAGResponse


def validate_citations(
    response: RAGResponse,
    retrieved_documents: list[dict],
) -> RAGResponse:
    if not isinstance(response, RAGResponse):
        raise ValueError("response must be a RAGResponse")

    if not isinstance(retrieved_documents, list):
        raise ValueError("retrieved_documents must be a list")

    valid_chunk_ids = set()

    for document in retrieved_documents:
        if not isinstance(document, dict):
            raise ValueError("Every document must be a dictionary")

        chunk_id = document.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Every document must have a valid chunk_id")

        valid_chunk_ids.add(chunk_id)

    if response.is_refusal:
        if response.citations:
            raise ValueError("Refusal responses cannot contain citations")

        return response

    invalid_citations = [
        citation
        for citation in response.citations
        if citation not in valid_chunk_ids
    ]

    if invalid_citations:
        raise ValueError(
            f"Invalid citations: {invalid_citations}"
        )

    return response