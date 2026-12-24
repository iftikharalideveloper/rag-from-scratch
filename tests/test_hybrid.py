import pytest

from retrieval.hybrid import reciprocal_rank_fusion


@pytest.fixture
def bm25_results():
    return [
        {"chunk_id": "chunk_001", "text": "Gaming laptop", "score": 8.5},
        {"chunk_id": "chunk_002", "text": "Business laptop", "score": 6.2},
        {"chunk_id": "chunk_003", "text": "Smartphone", "score": 4.1},
    ]


@pytest.fixture
def vector_results():
    return [
        {"chunk_id": "chunk_002", "text": "Business laptop", "score": 0.91},
        {"chunk_id": "chunk_001", "text": "Gaming laptop", "score": 0.87},
        {"chunk_id": "chunk_004", "text": "Wireless headphones", "score": 0.79},
    ]


# --------------------------------
# Basic RRF tests
# --------------------------------

def test_rrf_returns_results(bm25_results, vector_results):
    results = reciprocal_rank_fusion(bm25_results, vector_results)

    assert len(results) == 4


def test_rrf_combines_duplicate_documents(bm25_results, vector_results):
    results = reciprocal_rank_fusion(bm25_results, vector_results)

    chunk_ids = [document["chunk_id"] for document in results]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert "chunk_001" in chunk_ids
    assert "chunk_002" in chunk_ids


def test_rrf_ranks_higher_scoring_documents_first(
    bm25_results, vector_results
):
    results = reciprocal_rank_fusion(bm25_results, vector_results)

    scores = [document["rrf_score"] for document in results]

    assert scores == sorted(scores, reverse=True)


def test_rrf_combines_rank_positions(bm25_results, vector_results):
    results = reciprocal_rank_fusion(bm25_results, vector_results)

    result_by_id = {
        document["chunk_id"]: document
        for document in results
    }

    expected_score = (1 / 61) + (1 / 62)

    assert result_by_id["chunk_001"]["rrf_score"] == pytest.approx(
        expected_score
    )


def test_rrf_preserves_document_metadata(bm25_results, vector_results):
    results = reciprocal_rank_fusion(bm25_results, vector_results)

    result_by_id = {
        document["chunk_id"]: document
        for document in results
    }

    assert result_by_id["chunk_001"]["text"] == "Gaming laptop"
    assert result_by_id["chunk_001"]["score"] == 8.5
    assert "rrf_score" in result_by_id["chunk_001"]


def test_rrf_works_with_only_bm25_results(bm25_results):
    results = reciprocal_rank_fusion(bm25_results, [])

    assert len(results) == 3
    assert results[0]["chunk_id"] == "chunk_001"


def test_rrf_works_with_only_vector_results(vector_results):
    results = reciprocal_rank_fusion([], vector_results)

    assert len(results) == 3
    assert results[0]["chunk_id"] == "chunk_002"


def test_rrf_works_with_empty_results():
    results = reciprocal_rank_fusion([], [])

    assert results == []


# --------------------------------
# Validation tests
# --------------------------------

@pytest.mark.parametrize("invalid_k", [0, -1, 1.5, True, "60"])
def test_rrf_rejects_invalid_k(bm25_results, invalid_k):
    with pytest.raises(ValueError, match="k must be a positive integer"):
        reciprocal_rank_fusion(bm25_results, [], k=invalid_k)


@pytest.mark.parametrize(
    "invalid_results",
    [
        None,
        "invalid",
        {},
        123,
    ],
)
def test_rrf_rejects_invalid_bm25_results(invalid_results):
    with pytest.raises(ValueError, match="bm25_results must be a list"):
        reciprocal_rank_fusion(invalid_results, [])


@pytest.mark.parametrize(
    "invalid_results",
    [
        None,
        "invalid",
        {},
        123,
    ],
)
def test_rrf_rejects_invalid_vector_results(invalid_results):
    with pytest.raises(ValueError, match="vector_results must be a list"):
        reciprocal_rank_fusion([], invalid_results)


@pytest.mark.parametrize(
    "invalid_document",
    [
        "invalid",
        123,
        None,
        {},
        {"text": "Missing chunk ID"},
        {"chunk_id": ""},
        {"chunk_id": None},
        {"chunk_id": 123},
    ],
)
def test_rrf_rejects_invalid_documents(invalid_document):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([invalid_document], [])


def test_rrf_rejects_duplicate_ids_in_bm25_results():
    results = [
        {"chunk_id": "chunk_001", "text": "First"},
        {"chunk_id": "chunk_001", "text": "Duplicate"},
    ]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        reciprocal_rank_fusion(results, [])


def test_rrf_rejects_duplicate_ids_in_vector_results():
    results = [
        {"chunk_id": "chunk_001", "text": "First"},
        {"chunk_id": "chunk_001", "text": "Duplicate"},
    ]

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        reciprocal_rank_fusion([], results)