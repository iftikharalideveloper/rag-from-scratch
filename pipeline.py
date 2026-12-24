
import numpy as np

from retrieval.bm25 import build_bm25_index, search_bm25
from retrieval.vector import search_vector
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.filters import filter_documents
from retrieval.reranker import rerank_documents
from retrieval.query_rewriter import rewrite_query

from prompts import build_rag_messages
from gemini import generate_response
from validation import validate_citations


def run_rag_pipeline(
    query: str,
    documents: list[dict],
    vector_index: dict,
    embedding_model,
    reranker,
    gemini_client,
    filters: dict | None = None,
    retrieval_top_k: int = 10,
    final_top_k: int = 5,
) -> dict:

    # 1. Validate query
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    # 2. Validate documents
    if not isinstance(documents, list) or not documents:
        raise ValueError("Documents must be a non-empty list")

    if not all(
        isinstance(document, dict)
        and isinstance(document.get("text"), str)
        and document["text"].strip()
        for document in documents
    ):
        raise ValueError("Every document must contain non-empty text")

    # 3. Validate top_k values
    if (
        not isinstance(retrieval_top_k, int)
        or isinstance(retrieval_top_k, bool)
        or retrieval_top_k <= 0
    ):
        raise ValueError(
            "retrieval_top_k must be a positive integer"
        )

    if (
        not isinstance(final_top_k, int)
        or isinstance(final_top_k, bool)
        or final_top_k <= 0
    ):
        raise ValueError(
            "final_top_k must be a positive integer"
        )

    # 4. Validate filters
    if not isinstance(filters, (dict, type(None))):
        raise ValueError("filters must be a dictionary or None")

    # 5. Validate vector index structure
    if not isinstance(vector_index, dict):
        raise ValueError("vector_index must be a dictionary")

    if "documents" not in vector_index:
        raise ValueError(
            "vector_index must contain documents"
        )

    if "vectors" not in vector_index:
        raise ValueError(
            "vector_index must contain vectors"
        )

    indexed_documents = vector_index["documents"]
    indexed_vectors = vector_index["vectors"]

    if not isinstance(indexed_documents, list):
        raise ValueError(
            "vector_index documents must be a list"
        )

    if not indexed_documents:
        raise ValueError(
            "vector_index documents cannot be empty"
        )

    if not all(
        isinstance(document, dict)
        and isinstance(document.get("text"), str)
        and document["text"].strip()
        for document in indexed_documents
    ):
        raise ValueError(
            "Every indexed document must contain non-empty text"
        )

    # 6. Validate indexed document IDs
    vector_positions = {}

    for position, document in enumerate(indexed_documents):
        chunk_id = document.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                "Every indexed document must have a valid chunk_id"
            )

        if chunk_id in vector_positions:
            raise ValueError(
                "Duplicate chunk_id in vector index"
            )

        vector_positions[chunk_id] = position

    # 7. Validate vector array
    try:
        vector_array = np.asarray(
            indexed_vectors,
            dtype=np.float32,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "vector_index vectors must be a valid numeric array"
        ) from exc

    if vector_array.ndim != 2:
        raise ValueError(
            "vector_index vectors must be a 2D array"
        )

    if len(vector_array) != len(indexed_documents):
        raise ValueError(
            "Number of vectors must match number of indexed documents"
        )

    if vector_array.shape[1] == 0:
        raise ValueError(
            "Vector dimensions cannot be empty"
        )

    if not np.isfinite(vector_array).all():
        raise ValueError(
            "Vector index cannot contain NaN or infinite values"
        )

    # 8. Validate embedding model dimension
    expected_dimension = getattr(
        embedding_model,
        "dimension",
        None,
    )

    if (
        not isinstance(expected_dimension, int)
        or isinstance(expected_dimension, bool)
        or expected_dimension <= 0
    ):
        raise ValueError(
            "Embedding model dimension must be a positive integer"
        )

    if vector_array.shape[1] != expected_dimension:
        raise ValueError(
            "Vector dimensions do not match embedding model dimension"
        )

    # 9. Validate input document IDs
    document_ids = set()

    for document in documents:
        chunk_id = document.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                "Every document must have a valid chunk_id"
            )

        if chunk_id in document_ids:
            raise ValueError(
                "Duplicate chunk_id in input documents"
            )

        document_ids.add(chunk_id)

    # 10. Rewrite query
    rewritten = rewrite_query(query)
    rewritten_query = rewritten["rewritten_query"]

    # 11. Apply metadata filters
    filtered_documents = filter_documents(
        documents,
        filters or {},
    )

    retrieved_documents = []

    if filtered_documents:

        # 12. Match filtered documents with vector positions
        filtered_positions = []

        for document in filtered_documents:
            chunk_id = document["chunk_id"]

            if chunk_id not in vector_positions:
                raise ValueError(
                    f"Document missing from vector index: {chunk_id}"
                )

            filtered_positions.append(
                vector_positions[chunk_id]
            )

        # 13. Select matching vectors
        filtered_vectors = vector_array[filtered_positions]

        filtered_vector_index = {
            "documents": filtered_documents,
            "vectors": filtered_vectors,
        }

        # 14. Build BM25 index
        bm25_index = build_bm25_index(
            filtered_documents
        )

        # 15. BM25 retrieval
        bm25_results = search_bm25(
            bm25_index,
            filtered_documents,
            rewritten_query,
            top_k=retrieval_top_k,
        )

        # 16. Vector retrieval
        vector_results = search_vector(
            filtered_vector_index,
            rewritten_query,
            embedding_model,
            top_k=retrieval_top_k,
        )

        # 17. Hybrid retrieval using RRF
        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            vector_results,
        )

        # 18. CrossEncoder reranking
        retrieved_documents = rerank_documents(
            query,
            hybrid_results,
            reranker,
            top_k=final_top_k,
        )

    # 19. Build Gemini messages
    messages = build_rag_messages(
        query,
        retrieved_documents,
    )

    # 20. Generate structured response
    response = generate_response(
        gemini_client,
        messages,
    )

    # 21. Validate citations
    response = validate_citations(
        response,
        retrieved_documents,
    )

    return {
        "query": query,
        "rewritten_query": rewritten_query,
        "retrieved_documents": retrieved_documents,
        "response": response,
    }
