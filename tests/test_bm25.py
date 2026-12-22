
import pytest

from retrieval.bm25 import (
    tokenize,
    build_bm25_index,
    search_bm25,
)


# 1. Tokenization Tests

def test_tokenize_converts_text_to_lowercase():
    result = tokenize("Gaming Laptop With 16GB RAM")

    assert result == ["gaming", "laptop", "with", "16gb", "ram"]


# 2. Index Building Tests

def test_build_bm25_index():
    documents = [
        {"text": "Gaming laptop with graphics card"},
        {"text": "Business laptop for office work"},
        {"text": "Gaming mouse with RGB lighting"},
    ]

    index = build_bm25_index(documents)

    assert index is not None
    assert len(index.doc_freqs) == 3


# 3. Search and Ranking Tests

def test_search_bm25_returns_most_relevant_document_first():
    documents = [
        {
            "text": "Gaming laptop with dedicated graphics card",
            "product_id": "LAP-001",
        },
        {
            "text": "Business laptop for office work",
            "product_id": "LAP-002",
        },
        {
            "text": "Gaming mouse with RGB lighting",
            "product_id": "MOUSE-001",
        },
    ]

    index = build_bm25_index(documents)

    results = search_bm25(
        index=index,
        documents=documents,
        query="gaming laptop",
        top_k=3,
    )

    assert results[0]["product_id"] == "LAP-001"
    assert results[0]["score"] > results[1]["score"]


def test_search_bm25_preserves_metadata():
    documents = [
        {
            "text": "Gaming laptop with dedicated graphics",
            "product_id": "LAP-001",
            "category": "Laptop",
        },
        {
            "text": "Business laptop for office work",
            "product_id": "LAP-002",
            "category": "Laptop",
        },
    ]

    index = build_bm25_index(documents)

    results = search_bm25(
        index=index,
        documents=documents,
        query="gaming laptop",
        top_k=2,
    )

    assert results[0]["product_id"] == "LAP-001"
    assert results[0]["category"] == "Laptop"
    assert "score" in results[0]


# 4. Input Validation Tests

def test_search_bm25_rejects_invalid_top_k():
    documents = [
        {"text": "Gaming laptop"},
        {"text": "Business laptop"},
    ]

    index = build_bm25_index(documents)

    with pytest.raises(ValueError, match="top_k"):
        search_bm25(
            index=index,
            documents=documents,
            query="gaming",
            top_k=0,
        )


def test_search_bm25_rejects_empty_query():
    documents = [
        {"text": "Gaming laptop"},
        {"text": "Business laptop"},
    ]

    index = build_bm25_index(documents)

    with pytest.raises(ValueError, match="query"):
        search_bm25(
            index=index,
            documents=documents,
            query="",
        )


@pytest.mark.parametrize("top_k", [-1, 0, 1.5, True, "5"])
def test_search_bm25_rejects_invalid_top_k_values(top_k):
    documents = [{"text": "Gaming laptop"}]
    index = build_bm25_index(documents)

    with pytest.raises(ValueError, match="top_k"):
        search_bm25(
            index=index,
            documents=documents,
            query="gaming",
            top_k=top_k,
        )


@pytest.mark.parametrize("query", ["", "   ", "\n", None, 123])
def test_search_bm25_rejects_invalid_queries(query):
    documents = [{"text": "Gaming laptop"}]
    index = build_bm25_index(documents)

    with pytest.raises(ValueError, match="query"):
        search_bm25(
            index=index,
            documents=documents,
            query=query,
        )


# 5. Top-K Result Tests

def test_search_bm25_returns_at_most_top_k_results():
    documents = [
        {"text": "Gaming laptop"},
        {"text": "Business laptop"},
        {"text": "Gaming desktop"},
    ]

    index = build_bm25_index(documents)

    results = search_bm25(
        index=index,
        documents=documents,
        query="gaming laptop",
        top_k=2,
    )

    assert len(results) <= 2


def test_search_bm25_includes_score_in_results():
    documents = [
        {"text": "Gaming laptop"},
    ]

    index = build_bm25_index(documents)

    results = search_bm25(
        index=index,
        documents=documents,
        query="gaming laptop",
    )

    assert "score" in results[0]
    assert isinstance(results[0]["score"], float)


# 6. No Matching Results Test

def test_search_bm25_returns_empty_list_when_no_documents_match():
    documents = [
        {"text": "Gaming laptop"},
        {"text": "Business desktop"},
    ]

    index = build_bm25_index(documents)

    results = search_bm25(
        index=index,
        documents=documents,
        query="refrigerator",
    )

    assert results == []
