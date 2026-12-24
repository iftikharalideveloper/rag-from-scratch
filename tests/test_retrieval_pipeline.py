from retrieval.filters import filter_documents
from retrieval.bm25 import build_bm25_index, search_bm25
from retrieval.vector import build_vector_index, search_vector
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank_documents


class FakeEmbeddingModel:
    dimension = 3

    def embed_documents(self, texts):
        vectors = {
            "Gaming laptop with 16GB RAM and 512GB SSD": [1, 0, 0],
            "Business laptop with 16GB RAM and 1TB SSD": [0, 1, 0],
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


def test_full_retrieval_pipeline():
    documents = [
        {
            "chunk_id": "chunk_1",
            "text": "Gaming laptop with 16GB RAM and 512GB SSD",
            "source": "products.pdf",
            "ram": 16,
        },
        {
            "chunk_id": "chunk_2",
            "text": "Business laptop with 16GB RAM and 1TB SSD",
            "source": "products.pdf",
            "ram": 16,
        },
        {
            "chunk_id": "chunk_3",
            "text": "Gaming laptop with 8GB RAM and 256GB SSD",
            "source": "products.pdf",
            "ram": 8,
        },
    ]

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
