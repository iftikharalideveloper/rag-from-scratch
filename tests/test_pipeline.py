import numpy as np
import pytest

from unittest.mock import Mock

import pipeline
from schemas import RAGResponse

# --------------------------------------------------
# Fixtures
# --------------------------------------------------


@pytest.fixture
def documents():
    return [
        {
            "chunk_id": "chunk_1",
            "document_id": "doc_1",
            "text": "Gaming laptop with 16GB RAM and 512GB SSD.",
            "ram": 16,
            "category": "laptop",
        },
        {
            "chunk_id": "chunk_2",
            "document_id": "doc_2",
            "text": "Business laptop with 16GB RAM and 1TB SSD.",
            "ram": 16,
            "category": "laptop",
        },
        {
            "chunk_id": "chunk_3",
            "document_id": "doc_3",
            "text": "Gaming laptop with 8GB RAM and 256GB SSD.",
            "ram": 8,
            "category": "laptop",
        },
    ]


@pytest.fixture
def vector_index(documents):
    return {
        "documents": documents,
        "vectors": np.array(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.9, 0.1],
            ],
            dtype=np.float32,
        ),
    }


@pytest.fixture
def embedding_model():
    model = Mock()
    model.dimension = 2
    model.embed_query.return_value = [1.0, 0.0]
    return model


@pytest.fixture
def reranker():
    model = Mock()

    def predict(pairs):
        scores = []

        for query, text in pairs:
            if "Gaming laptop" in text:
                scores.append(0.95)
            else:
                scores.append(0.80)

        return np.array(scores)

    model.predict.side_effect = predict

    return model


@pytest.fixture
def gemini_client():
    return Mock()


@pytest.fixture
def mock_generation(monkeypatch):
    response = RAGResponse(
        answer="Gaming laptop has 16GB RAM.",
        citations=["chunk_1"],
        is_refusal=False,
    )

    generate = Mock(return_value=response)

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        generate,
    )

    return generate


# --------------------------------------------------
# Pipeline Functional Tests
# --------------------------------------------------


def test_pipeline_returns_valid_response(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    mock_generation,
):
    result = pipeline.run_rag_pipeline(
        query="I need a gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=reranker,
        gemini_client=gemini_client,
        filters={"ram": {"gte": 16}},
    )

    assert result["query"] == "I need a gaming laptop"

    assert result["rewritten_query"] == (
        "i need a gaming laptop gaming performance graphics"
    )

    assert isinstance(result["response"], RAGResponse)

    assert result["response"].answer == ("Gaming laptop has 16GB RAM.")

    assert result["response"].is_refusal is False

    assert result["response"].citations == ["chunk_1"]


def test_pipeline_applies_metadata_filters(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    mock_generation,
):
    result = pipeline.run_rag_pipeline(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=reranker,
        gemini_client=gemini_client,
        filters={"ram": {"gte": 16}},
    )

    retrieved_ids = {document["chunk_id"] for document in result["retrieved_documents"]}

    assert "chunk_3" not in retrieved_ids

    assert all(document["ram"] >= 16 for document in result["retrieved_documents"])


def test_pipeline_preserves_document_metadata(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    mock_generation,
):
    result = pipeline.run_rag_pipeline(
        query="gaming laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=reranker,
        gemini_client=gemini_client,
    )

    for document in result["retrieved_documents"]:
        assert "chunk_id" in document
        assert "document_id" in document
        assert "text" in document
        assert "ram" in document
        assert "rerank_score" in document


def test_pipeline_generates_refusal_when_filter_returns_no_documents(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    monkeypatch,
):
    refusal = RAGResponse(
        answer="I don't have enough information.",
        citations=[],
        is_refusal=True,
    )

    generate = Mock(return_value=refusal)

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        generate,
    )

    result = pipeline.run_rag_pipeline(
        query="Find a laptop",
        documents=documents,
        vector_index=vector_index,
        embedding_model=embedding_model,
        reranker=reranker,
        gemini_client=gemini_client,
        filters={"ram": {"gte": 64}},
    )

    assert result["retrieved_documents"] == []

    assert result["response"].is_refusal is True

    assert result["response"].citations == []

    reranker.predict.assert_not_called()


def test_pipeline_rejects_invalid_citations(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    monkeypatch,
):
    invalid_response = RAGResponse(
        answer="Some unsupported answer.",
        citations=["chunk_99"],
        is_refusal=False,
    )

    monkeypatch.setattr(
        pipeline,
        "generate_response",
        Mock(return_value=invalid_response),
    )

    with pytest.raises(ValueError, match="Invalid citations"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_missing_vector_document(
    documents,
    embedding_model,
    reranker,
    gemini_client,
    mock_generation,
):
    broken_index = {
        "documents": documents[:2],
        "vectors": np.array(
            [
                [1.0, 0.0],
                [0.8, 0.2],
            ],
            dtype=np.float32,
        ),
    }

    with pytest.raises(ValueError, match="Document missing from vector index"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=broken_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_invalid_query(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    with pytest.raises(ValueError, match="Query"):
        pipeline.run_rag_pipeline(
            query=" ",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


# --------------------------------------------------
# Invalid Input Tests
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [0, -1, True, 1.5],
)
def test_pipeline_rejects_invalid_retrieval_top_k(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    value,
):
    with pytest.raises(ValueError, match="retrieval_top_k"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
            retrieval_top_k=value,
        )


def test_pipeline_rejects_invalid_final_top_k(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    with pytest.raises(ValueError, match="final_top_k"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
            final_top_k=True,
        )


def test_pipeline_rejects_invalid_filters(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    with pytest.raises(ValueError, match="filters"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
            filters=["invalid"],
        )


# --------------------------------------------------
# Vector Index Validation Tests
# --------------------------------------------------


def test_pipeline_rejects_vector_index_missing_vectors(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    broken_index = {
        "documents": vector_index["documents"],
    }

    with pytest.raises(ValueError, match="vector_index"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=broken_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_vector_count_mismatch(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    broken_index = {
        "documents": vector_index["documents"],
        "vectors": vector_index["vectors"][:2],
    }

    with pytest.raises(ValueError, match="vectors"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=broken_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_non_2d_vectors(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    broken_index = {
        "documents": vector_index["documents"],
        "vectors": np.array(
            [1.0, 0.0],
            dtype=np.float32,
        ),
    }

    with pytest.raises(ValueError, match="2D"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=broken_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_embedding_dimension_mismatch(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    embedding_model.dimension = 384

    with pytest.raises(ValueError, match="dimension"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


def test_pipeline_rejects_embedding_dimension_mismatch(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
):
    embedding_model.dimension = 384

    with pytest.raises(ValueError, match="dimension"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )


@pytest.mark.parametrize(
    "invalid_dimension",
    [0, -1, True, 1.5, "384", None],
)
def test_pipeline_rejects_invalid_embedding_dimension(
    documents,
    vector_index,
    embedding_model,
    reranker,
    gemini_client,
    invalid_dimension,
):
    embedding_model.dimension = invalid_dimension

    with pytest.raises(ValueError, match="dimension"):
        pipeline.run_rag_pipeline(
            query="gaming laptop",
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            gemini_client=gemini_client,
        )
