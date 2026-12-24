import pytest

from retrieval.filters import filter_documents


@pytest.fixture
def documents():
    return [
        {
            "chunk_id": "chunk_001",
            "category": "Laptop",
            "brand": "TechMart",
            "ram": 16,
            "price": 150000,
        },
        {
            "chunk_id": "chunk_002",
            "category": "Laptop",
            "brand": "TechMart",
            "ram": 8,
            "price": 120000,
        },
        {
            "chunk_id": "chunk_003",
            "category": "Laptop",
            "brand": "TechMart",
            "ram": 32,
            "price": 220000,
        },
        {
            "chunk_id": "chunk_004",
            "category": "Smartphone",
            "brand": "TechMart",
            "ram": 8,
            "price": 85000,
        },
    ]


# --------------------------------
# Basic filtering tests
# --------------------------------

def test_filter_documents_exact_match(documents):
    results = filter_documents(
        documents,
        {"category": "Laptop"},
    )

    assert len(results) == 3
    assert all(doc["category"] == "Laptop" for doc in results)


def test_filter_documents_gte(documents):
    results = filter_documents(
        documents,
        {"ram": {"gte": 16}},
    )

    assert len(results) == 2
    assert all(doc["ram"] >= 16 for doc in results)


def test_filter_documents_lte(documents):
    results = filter_documents(
        documents,
        {"price": {"lte": 150000}},
    )

    assert len(results) == 3
    assert all(doc["price"] <= 150000 for doc in results)


def test_filter_documents_multiple_conditions(documents):
    results = filter_documents(
        documents,
        {
            "category": "Laptop",
            "ram": {"gte": 16},
            "price": {"lte": 180000},
        },
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_001"


def test_filter_documents_returns_empty_when_no_match(documents):
    results = filter_documents(
        documents,
        {"ram": {"gte": 64}},
    )

    assert results == []


def test_filter_documents_empty_filters(documents):
    results = filter_documents(documents, {})

    assert results == documents
    assert results is not documents


def test_filter_documents_preserves_original_data(documents):
    results = filter_documents(
        documents,
        {"chunk_id": "chunk_001"},
    )

    assert results[0] == documents[0]


# --------------------------------
# Missing metadata tests
# --------------------------------

def test_filter_documents_missing_field():
    documents = [
        {"chunk_id": "chunk_001", "ram": 16},
        {"chunk_id": "chunk_002"},
    ]

    results = filter_documents(
        documents,
        {"ram": {"gte": 16}},
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_001"


# --------------------------------
# Input validation tests
# --------------------------------

@pytest.mark.parametrize(
    "invalid_documents",
    [None, "invalid", {}, 123],
)
def test_filter_documents_rejects_invalid_documents(
    invalid_documents,
):
    with pytest.raises(ValueError, match="documents must be a list"):
        filter_documents(invalid_documents, {})


@pytest.mark.parametrize(
    "invalid_filters",
    [None, "invalid", [], 123],
)
def test_filter_documents_rejects_invalid_filters(
    documents, invalid_filters
):
    with pytest.raises(ValueError, match="filters must be a dictionary"):
        filter_documents(documents, invalid_filters)


def test_filter_documents_rejects_invalid_document_item():
    with pytest.raises(ValueError, match="Every document must be a dictionary"):
        filter_documents(["invalid"], {"ram": {"gte": 16}})


def test_filter_documents_rejects_empty_condition(documents):
    with pytest.raises(ValueError, match="Filter condition cannot be empty"):
        filter_documents(documents, {"ram": {}})


def test_filter_documents_rejects_unsupported_operator(documents):
    with pytest.raises(ValueError, match="Unsupported operator"):
        filter_documents(documents, {"ram": {"gt": 16}})


# --------------------------------
# Numeric validation tests
# --------------------------------

@pytest.mark.parametrize(
    "invalid_value",
    ["16", None, True, "unknown"],
)
def test_filter_documents_rejects_non_numeric_values(invalid_value):
    documents = [
        {"chunk_id": "chunk_001", "ram": invalid_value}
    ]

    results = filter_documents(
        documents,
        {"ram": {"gte": 16}},
    )

    assert results == []


def test_filter_documents_rejects_boolean_expected_value():
    documents = [
        {"chunk_id": "chunk_001", "ram": 16}
    ]

    results = filter_documents(
        documents,
        {"ram": {"gte": True}},
    )

    assert results == []