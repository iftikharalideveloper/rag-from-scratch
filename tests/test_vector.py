import numpy as np
import pytest

from retrieval.vector import build_vector_index, search_vector


class FakeEmbeddingModel:
    dimension = 3

    def embed_documents(self, texts):
        vectors = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        return vectors[:len(texts)]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


class WrongDimensionModel(FakeEmbeddingModel):
    dimension = 4


class WrongCountModel(FakeEmbeddingModel):
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0]]


class WrongShapeModel(FakeEmbeddingModel):
    def embed_documents(self, texts):
        return [1.0, 0.0, 0.0]


class WrongQueryDimensionModel(FakeEmbeddingModel):
    def embed_query(self, text):
        return [1.0, 0.0]


class WrongQueryShapeModel(FakeEmbeddingModel):
    def embed_query(self, text):
        return [[1.0, 0.0, 0.0]]


@pytest.fixture
def documents():
    return [
        {"text": "Gaming laptop", "product_id": "LAP-001"},
        {"text": "Business laptop", "product_id": "LAP-002"},
        {"text": "Smartphone", "product_id": "PHONE-001"},
    ]


@pytest.fixture
def model():
    return FakeEmbeddingModel()


@pytest.fixture
def vector_index(documents, model):
    return build_vector_index(documents, model)


# --------------------------------
# build_vector_index() tests
# --------------------------------

def test_build_vector_index(vector_index):
    assert len(vector_index["documents"]) == 3
    assert vector_index["vectors"].shape == (3, 3)


def test_build_vector_index_preserves_documents(documents, vector_index):
    assert vector_index["documents"] == documents


def test_build_vector_index_returns_numpy_array(vector_index):
    assert isinstance(vector_index["vectors"], np.ndarray)


def test_build_vector_index_uses_float32(vector_index):
    assert vector_index["vectors"].dtype == np.float32


def test_build_vector_index_rejects_empty_documents(model):
    with pytest.raises(ValueError, match="Documents cannot be empty"):
        build_vector_index([], model)


@pytest.mark.parametrize(
    "invalid_document",
    [
        {},
        {"text": ""},
        {"text": "   "},
        {"text": None},
        {"text": 123},
        "Gaming laptop",
    ],
)
def test_build_vector_index_rejects_invalid_documents(
    model, invalid_document
):
    with pytest.raises(ValueError, match="Every document must contain non-empty text"):
        build_vector_index([invalid_document], model)


def test_build_vector_index_rejects_wrong_vector_count(documents):
    with pytest.raises(ValueError, match="Number of vectors must match"):
        build_vector_index(documents, WrongCountModel())


def test_build_vector_index_rejects_wrong_vector_shape(documents):
    with pytest.raises(ValueError, match="2D array"):
        build_vector_index(documents, WrongShapeModel())


def test_build_vector_index_rejects_dimension_mismatch(documents):
    with pytest.raises(ValueError, match="Embedding dimensions do not match"):
        build_vector_index(documents, WrongDimensionModel())


# --------------------------------
# search_vector() tests
# --------------------------------

def test_search_vector_returns_ranked_results(vector_index, model):
    results = search_vector(
        vector_index,
        "gaming laptop",
        model,
    )

    assert len(results) == 2
    assert results[0]["product_id"] == "LAP-001"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["score"] == pytest.approx(0.0)


def test_search_vector_returns_top_k(vector_index, model):
    results = search_vector(
        vector_index,
        "gaming laptop",
        model,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["product_id"] == "LAP-001"


def test_search_vector_preserves_document_metadata(vector_index, model):
    results = search_vector(
        vector_index,
        "gaming laptop",
        model,
        top_k=1,
    )

    assert results[0]["text"] == "Gaming laptop"
    assert results[0]["product_id"] == "LAP-001"
    assert "score" in results[0]


@pytest.mark.parametrize("invalid_top_k", [0, -1, 1.5, True, "2"])
def test_search_vector_rejects_invalid_top_k(
    vector_index, model, invalid_top_k
):
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        search_vector(
            vector_index,
            "gaming laptop",
            model,
            top_k=invalid_top_k,
        )


@pytest.mark.parametrize("invalid_query", ["", "   ", None, 123])
def test_search_vector_rejects_invalid_query(
    vector_index, model, invalid_query
):
    with pytest.raises(ValueError, match="Query must be a non-empty string"):
        search_vector(
            vector_index,
            invalid_query,
            model,
        )


def test_search_vector_rejects_query_dimension_mismatch(
    vector_index,
):
    with pytest.raises(ValueError, match="dimensions must match"):
        search_vector(
            vector_index,
            "gaming laptop",
            WrongQueryDimensionModel(),
        )


def test_search_vector_rejects_query_with_wrong_shape(
    vector_index,
):
    with pytest.raises(ValueError, match="Query embedding must be a 1D vector"):
        search_vector(
            vector_index,
            "gaming laptop",
            WrongQueryShapeModel(),
        )