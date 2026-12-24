import pytest

from retrieval.reranker import rerank_documents


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.received_pairs = None

    def predict(self, pairs):
        self.received_pairs = pairs
        return self.scores


@pytest.fixture
def documents():
    return [
        {
            "chunk_id": "chunk_1",
            "text": "Gaming laptop with 16GB RAM",
            "source": "products.pdf",
        },
        {
            "chunk_id": "chunk_2",
            "text": "Business laptop with 16GB RAM",
            "source": "products.pdf",
        },
        {
            "chunk_id": "chunk_3",
            "text": "Gaming laptop with 8GB RAM",
            "source": "products.pdf",
        },
    ]


@pytest.fixture
def fake_reranker():
    return FakeReranker([0.95, 0.80, 0.90])


def test_rerank_documents_sorts_by_score(documents, fake_reranker):
    results = rerank_documents(
        "Gaming laptop with 16GB RAM",
        documents,
        fake_reranker,
    )

    assert [
        document["chunk_id"] for document in results
    ] == ["chunk_1", "chunk_3", "chunk_2"]


def test_rerank_documents_preserves_metadata(documents, fake_reranker):
    results = rerank_documents(
        "Gaming laptop",
        documents,
        fake_reranker,
    )

    assert results[0]["source"] == "products.pdf"
    assert results[0]["text"] == "Gaming laptop with 16GB RAM"
    assert results[0]["rerank_score"] == 0.95


def test_rerank_documents_respects_top_k(documents, fake_reranker):
    results = rerank_documents(
        "Gaming laptop",
        documents,
        fake_reranker,
        top_k=2,
    )

    assert len(results) == 2


def test_rerank_documents_creates_query_document_pairs(
    documents, fake_reranker
):
    query = "Gaming laptop"

    rerank_documents(query, documents, fake_reranker)

    assert fake_reranker.received_pairs == [
        (query, document["text"])
        for document in documents
    ]


def test_rerank_documents_returns_empty_list_for_empty_documents(
    fake_reranker,
):
    results = rerank_documents(
        "Gaming laptop",
        [],
        fake_reranker,
    )

    assert results == []
    assert fake_reranker.received_pairs is None


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123],
)
def test_rerank_documents_rejects_invalid_query(
    documents, fake_reranker, query
):
    with pytest.raises(ValueError):
        rerank_documents(query, documents, fake_reranker)


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True, "2"],
)
def test_rerank_documents_rejects_invalid_top_k(
    documents, fake_reranker, top_k
):
    with pytest.raises(ValueError):
        rerank_documents(
            "Gaming laptop",
            documents,
            fake_reranker,
            top_k,
        )


@pytest.mark.parametrize(
    "invalid_documents",
    [
        "not a list",
        [None],
        ["invalid"],
        [{}],
        [{"text": ""}],
        [{"text": "   "}],
        [{"text": 123}],
    ],
)
def test_rerank_documents_rejects_invalid_documents(
    fake_reranker, invalid_documents
):
    with pytest.raises(ValueError):
        rerank_documents(
            "Gaming laptop",
            invalid_documents,
            fake_reranker,
        )


def test_rerank_documents_rejects_mismatched_scores(documents):
    fake_reranker = FakeReranker([0.95])

    with pytest.raises(ValueError):
        rerank_documents(
            "Gaming laptop",
            documents,
            fake_reranker,
        )