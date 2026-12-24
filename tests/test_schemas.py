import pytest
from pydantic import ValidationError

from schemas import RAGResponse


def test_valid_normal_response():
    response = RAGResponse(
        answer="TechMart ProBook 15 has 16GB RAM.",
        citations=["chunk_1"],
        is_refusal=False,
    )

    assert response.answer == "TechMart ProBook 15 has 16GB RAM."
    assert response.citations == ["chunk_1"]
    assert response.is_refusal is False


def test_valid_refusal_response():
    response = RAGResponse(
        answer="I don't know based on the available TechMart information.",
        citations=[],
        is_refusal=True,
    )

    assert response.is_refusal is True
    assert response.citations == []


def test_empty_answer_is_rejected():
    with pytest.raises(ValidationError):
        RAGResponse(
            answer="",
            citations=[],
            is_refusal=False,
        )


def test_missing_is_refusal_is_rejected():
    with pytest.raises(ValidationError):
        RAGResponse(
            answer="Some answer.",
            citations=[],
        )


def test_citations_must_be_strings():
    with pytest.raises(ValidationError):
        RAGResponse(
            answer="Some answer.",
            citations=[123],
            is_refusal=False,
        )


def test_citations_default_to_empty_list():
    response = RAGResponse(
        answer="Some answer.",
        is_refusal=False,
    )

    assert response.citations == []


def test_each_response_has_independent_citations_list():
    response_1 = RAGResponse(
        answer="Answer one.",
        is_refusal=False,
    )
    response_2 = RAGResponse(
        answer="Answer two.",
        is_refusal=False,
    )

    response_1.citations.append("chunk_1")

    assert response_1.citations == ["chunk_1"]
    assert response_2.citations == []