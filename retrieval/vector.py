import numpy as np


def build_vector_index(
    documents: list[dict],
    embedding_model,
) -> dict:

    if not documents:
        raise ValueError("Documents cannot be empty")

    if not all(
        isinstance(document, dict)
        and isinstance(document.get("text"), str)
        and document["text"].strip()
        for document in documents
    ):
        raise ValueError("Every document must contain non-empty text")

    texts = [document["text"] for document in documents]

    vectors = embedding_model.embed_documents(texts)

    vector_array = np.asarray(vectors, dtype=np.float32)

    if vector_array.ndim != 2:
        raise ValueError("Document embeddings must be a 2D array")

    if len(vector_array) != len(documents):
        raise ValueError("Number of vectors must match number of documents")

    if vector_array.shape[1] != embedding_model.dimension:
        raise ValueError("Embedding dimensions do not match")

    return {
        "documents": documents,
        "vectors": vector_array,
    }


def search_vector(
    index: dict,
    query: str,
    embedding_model,
    top_k: int = 2,
) -> list[dict]:

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    query_vector = embedding_model.embed_query(query)

    query_array = np.asarray(query_vector, dtype=np.float32)

    document_vectors = index["vectors"]

    if query_array.ndim != 1:
        raise ValueError("Query embedding must be a 1D vector")

    if query_array.shape[0] != document_vectors.shape[1]:
        raise ValueError("Query and document dimensions must match")

    similarities = document_vectors @ query_array

    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    results = [
        {
            **index["documents"][i],
            "score": float(similarities[i]),
        }
        for i in ranked_indices
    ]

    return results
