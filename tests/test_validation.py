import pytest

from schemas import RAGResponse
from validation import validate_citations


@pytest.fixture
def retrieved_documents():
    return [
        {
            "chunk_id": "chunk_1",
            "text": "ProBook has 16GB RAM.",
        },
        {
            "chunk_id": "chunk_2",
            "text": "ProBook has 512GB SSD.",
        },
    ]


def test_accepts_valid_citations(retrieved_documents):
    response = RAGResponse(
        answer="ProBook has 16GB RAM.",
        citations=["chunk_1"],
        is_refusal=False,
    )

    result = validate_citations(response, retrieved_documents)

    assert result == response


def test_accepts_multiple_valid_citations(retrieved_documents):
    response = RAGResponse(
        answer="ProBook has 16GB RAM and 512GB SSD.",
        citations=["chunk_1", "chunk_2"],
        is_refusal=False,
    )

    result = validate_citations(response, retrieved_documents)

    assert result.citations == ["chunk_1", "chunk_2"]


def test_rejects_unknown_citation(retrieved_documents):
    response = RAGResponse(
        answer="ProBook has 32GB RAM.",
        citations=["chunk_99"],
        is_refusal=False,
    )

    with pytest.raises(ValueError, match="Invalid citations"):
        validate_citations(response, retrieved_documents)


def test_rejects_mixed_valid_and_invalid_citations(
    retrieved_documents,
):
    response = RAGResponse(
        answer="ProBook has 16GB RAM.",
        citations=["chunk_1", "chunk_99"],
        is_refusal=False,
    )

    with pytest.raises(ValueError, match="Invalid citations"):
        validate_citations(response, retrieved_documents)


def test_accepts_refusal_without_citations():
    response = RAGResponse(
        answer="I don't have enough information.",
        citations=[],
        is_refusal=True,
    )

    result = validate_citations(response, [])

    assert result.is_refusal is True
    assert result.citations == []


def test_rejects_refusal_with_citations(retrieved_documents):
    response = RAGResponse(
        answer="I don't have enough information.",
        citations=["chunk_1"],
        is_refusal=True,
    )

    with pytest.raises(ValueError, match="Refusal responses"):
        validate_citations(response, retrieved_documents)


def test_rejects_invalid_response_type(retrieved_documents):
    with pytest.raises(ValueError, match="RAGResponse"):
        validate_citations({}, retrieved_documents)


def test_rejects_invalid_documents():
    response = RAGResponse(
        answer="Answer.",
        citations=[],
        is_refusal=False,
    )

    with pytest.raises(ValueError, match="dictionary"):
        validate_citations(response, ["invalid"])


def test_rejects_missing_chunk_id():
    response = RAGResponse(
        answer="Answer.",
        citations=[],
        is_refusal=False,
    )

    with pytest.raises(ValueError, match="chunk_id"):
        validate_citations(
            response,
            [{"text": "Some content"}],
        )


def test_accepts_empty_citations_for_non_refusal():
    response = RAGResponse(
        answer="Answer.",
        citations=[],
        is_refusal=False,
    )

    result = validate_citations(response, [])

    assert result.citations == []