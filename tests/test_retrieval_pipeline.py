from unittest.mock import Mock

import pipeline

from retrieval.filters import filter_documents
from retrieval.bm25 import build_bm25_index, search_bm25
from retrieval.vector import build_vector_index, search_vector
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank_documents

# --------------------------------------------------
# Fake Models
# --------------------------------------------------


class FakeEmbeddingModel:
    dimension = 3

    def embed_documents(self, texts):
        vectors = {
            "Gaming laptop with 16GB RAM and 512GB SSD": [1, 0, 0],
            "Business laptop with 16GB RAM and 1TB SSD": [0, 1, 0],
            "Gaming laptop with 8GB RAM and 256GB SSD": [0, 0, 1],
        }

        return [vectors[text] for text in texts]

    def embed_query(self, text):
        return [1, 0, 0]


class FakeReranker:
    def predict(self, pairs):
        scores = []

        for query, document in pairs:
            if "Gaming laptop" in document:
                scores.append(0.95)
            else:
                scores.append(0.80)

        return scores


# --------------------------------------------------
# Shared Test Documents
# --------------------------------------------------


def retrieval_documents():
    return [
        {
            "chunk_id": "chunk_1",
            "document_id": "doc_1",
            "text": "Gaming laptop with 16GB RAM and 512GB SSD",
            "source": "products.pdf",
            "ram": 16,
        },
        {
            "chunk_id": "chunk_2",
            "document_id": "doc_2",
            "text": "Business laptop with 16GB RAM and 1TB SSD",
            "source": "products.pdf",
            "ram": 16,
        },
        {
            "chunk_id": "chunk_3",
            "document_id": "doc_3",
            "text": "Gaming laptop with 8GB RAM and 256GB SSD",
            "source": "products.pdf",
            "ram": 8,
        },
    ]


# --------------------------------------------------
# Full Retrieval Integration Test
# --------------------------------------------------


def test_full_retrieval_pipeline():
    documents = retrieval_documents()

    query = "gaming laptop 16GB RAM"

    # 1. Metadata filtering
    filtered_documents = filter_documents(
        documents,
        {"ram": {"gte": 16}},
    )

    assert len(filtered_documents) == 2

    assert all(document["ram"] >= 16 for document in filtered_documents)

    # 2. BM25 retrieval
    bm25_index = build_bm25_index(filtered_documents)

    bm25_results = search_bm25(
        bm25_index,
        filtered_documents,
        query,
        top_k=2,
    )

    assert len(bm25_results) == 2

    # 3. Vector retrieval
    embedding_model = FakeEmbeddingModel()

    vector_index = build_vector_index(
        filtered_documents,
        embedding_model,
    )

    vector_results = search_vector(
        vector_index,
        query,
        embedding_model,
        top_k=2,
    )

    assert vector_results[0]["chunk_id"] == "chunk_1"

    # 4. Hybrid retrieval
    hybrid_results = reciprocal_rank_fusion(
        bm25_results,
        vector_results,
    )

    assert len(hybrid_results) == 2

    assert hybrid_results[0]["chunk_id"] == "chunk_1"

    # 5. CrossEncoder reranking
    reranker = FakeReranker()

    final_results = rerank_documents(
        query,
        hybrid_results,
        reranker,
        top_k=2,
    )

    assert len(final_results) == 2

    assert final_results[0]["chunk_id"] == "chunk_1"

    assert final_results[0]["rerank_score"] == 0.95

    # 6. Verify metadata preservation
    assert final_results[0]["source"] == "products.pdf"

    assert all(
        "chunk_id" in document and "source" in document for document in final_results
    )

    assert all(document["chunk_id"] != "chunk_3" for document in final_results)


# --------------------------------------------------
# retrieve_documents() Tests
# --------------------------------------------------


def test_retrieve_documents_returns_ranked_results():
    documents = retrieval_documents()

    embedding_model = FakeEmbeddingModel()

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    result = pipeline.retrieve_documents(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=FakeReranker(),
        filters={"ram": {"gte": 16}},
    )

    assert result["query"] == "gaming laptop"

    assert result["rewritten_query"] == ("gaming laptop gaming performance graphics")

    assert len(result["retrieved_documents"]) == 2

    assert result["retrieved_documents"][0]["chunk_id"] == "chunk_1"


def test_retrieve_documents_applies_metadata_filters():
    documents = retrieval_documents()

    embedding_model = FakeEmbeddingModel()

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    result = pipeline.retrieve_documents(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=FakeReranker(),
        filters={"ram": {"gte": 16}},
    )

    retrieved = result["retrieved_documents"]

    assert all(document["ram"] >= 16 for document in retrieved)

    retrieved_ids = {document["chunk_id"] for document in retrieved}

    assert "chunk_3" not in retrieved_ids


def test_retrieve_documents_preserves_metadata():
    documents = retrieval_documents()

    embedding_model = FakeEmbeddingModel()

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    result = pipeline.retrieve_documents(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=FakeReranker(),
        filters={"ram": {"gte": 16}},
    )

    for document in result["retrieved_documents"]:
        assert "chunk_id" in document
        assert "document_id" in document
        assert "text" in document
        assert "source" in document
        assert "ram" in document
        assert "rerank_score" in document


def test_retrieve_documents_does_not_generate_response(
    monkeypatch,
):
    documents = retrieval_documents()

    embedding_model = FakeEmbeddingModel()

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    generation_mock = Mock(
        side_effect=AssertionError("Retrieval must not call Gemini generation")
    )

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        generation_mock,
    )

    result = pipeline.retrieve_documents(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=FakeReranker(),
        filters={"ram": {"gte": 16}},
    )

    assert result["retrieved_documents"]

    generation_mock.assert_not_called()


def test_retrieve_documents_returns_empty_when_filter_matches_nothing():
    documents = retrieval_documents()

    embedding_model = FakeEmbeddingModel()

    reranker = Mock()

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    result = pipeline.retrieve_documents(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=reranker,
        filters={"ram": {"gte": 64}},
    )

    assert result["retrieved_documents"] == []

    reranker.predict.assert_not_called()
