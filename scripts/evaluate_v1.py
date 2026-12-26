
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from corpus import load_corpus
from embeddings.local import LocalEmbeddingModel
from retrieval.vector import build_vector_index, search_vector
from retrieval.bm25 import build_bm25_index, search_bm25
from retrieval.hybrid import reciprocal_rank_fusion


# --------------------------------------------------
# Configuration
# --------------------------------------------------

GOLDEN_FILE = ROOT_DIR / "golden.json"

REPORT_DIR = ROOT_DIR / "reports" / "assignment-6"
REPORT_FILE = REPORT_DIR / "v1-hybrid.json"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

TOP_K = 5
RRF_K = 60


# --------------------------------------------------
# Load golden dataset
# --------------------------------------------------

def load_golden_dataset() -> list[dict]:

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden dataset must be a non-empty list")

    return questions


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main() -> None:

    print("\n========== V1 HYBRID EVALUATION ==========")

    questions = load_golden_dataset()

    answerable = [
        item for item in questions
        if not item["expected_refusal"]
    ]

    refusal = [
        item for item in questions
        if item["expected_refusal"]
    ]

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {len(answerable)}")
    print(f"Refusal questions excluded: {len(refusal)}")

    # Load corpus
    print("\n========== LOADING CORPUS ==========")

    documents = load_corpus()

    print(f"Corpus chunks: {len(documents)}")

    corpus_ids = {
        document["chunk_id"] for document in documents
    }

    for item in answerable:
        for chunk_id in item["expected_chunk_ids"]:
            if chunk_id not in corpus_ids:
                raise ValueError(
                    f"Missing expected chunk: {chunk_id}"
                )

    print("Golden chunk references: VALID")

    # Initialize embedding model
    print("\n========== LOADING EMBEDDING MODEL ==========")

    embedding_model = LocalEmbeddingModel(
        model_name=EMBEDDING_MODEL_NAME
    )

    print(f"Model: {EMBEDDING_MODEL_NAME}")
    print(f"Dimensions: {embedding_model.dimension}")

    # Build vector index
    print("\n========== BUILDING VECTOR INDEX ==========")

    vector_index = build_vector_index(
        documents,
        embedding_model
    )

    print(f"Vector shape: {vector_index['vectors'].shape}")

    # Build BM25 index
    print("\n========== BUILDING BM25 INDEX ==========")

    bm25_index = build_bm25_index(documents)

    print("BM25 index: READY")

    # Evaluate hybrid retrieval
    print("\n========== RUNNING HYBRID RECALL@5 ==========")

    total_hits = 0
    total_expected = 0

    question_recalls = []
    results = []

    for item in answerable:

        query = item["question"]
        expected_ids = set(item["expected_chunk_ids"])

        # BM25 retrieval
        bm25_results = search_bm25(
            index=bm25_index,
            documents=documents,
            query=query,
            top_k=TOP_K,
        )

        # Remove zero-score BM25 results
        bm25_results = [
            document
            for document in bm25_results
            if document["score"] > 0
        ]

        # Vector retrieval
        vector_results = search_vector(
            index=vector_index,
            query=query,
            embedding_model=embedding_model,
            top_k=TOP_K,
        )

        # Reciprocal Rank Fusion
        hybrid_results = reciprocal_rank_fusion(
            bm25_results=bm25_results,
            vector_results=vector_results,
            k=RRF_K,
        )

        # Final top K results
        retrieved = hybrid_results[:TOP_K]

        retrieved_ids = [
            document["chunk_id"]
            for document in retrieved
        ]

        found_ids = expected_ids.intersection(retrieved_ids)
        missed_ids = expected_ids - set(retrieved_ids)

        hits = len(found_ids)
        expected_count = len(expected_ids)

        recall = hits / expected_count

        total_hits += hits
        total_expected += expected_count
        question_recalls.append(recall)

        result = {
            "id": item["id"],
            "question": query,
            "expected_chunk_ids": sorted(expected_ids),
            "bm25_candidate_ids": [
                document["chunk_id"]
                for document in bm25_results
            ],
            "vector_candidate_ids": [
                document["chunk_id"]
                for document in vector_results
            ],
            "retrieved_chunk_ids": retrieved_ids,
            "found_chunk_ids": sorted(found_ids),
            "missed_chunk_ids": sorted(missed_ids),
            "hits": hits,
            "expected": expected_count,
            "recall_at_5": recall,
        }

        results.append(result)

        print(
            f"Question {item['id']:02d}: "
            f"{recall:.2%} ({hits}/{expected_count})"
        )

    # Aggregate metrics
    micro_recall = total_hits / total_expected

    macro_recall = sum(question_recalls) / len(question_recalls)

    print("\n========== V1 FINAL RESULTS ==========")

    print(f"Evaluated questions: {len(results)}")
    print(f"Expected relevant chunks: {total_expected}")
    print(f"Retrieved relevant chunks: {total_hits}")
    print(f"Micro Recall@5: {micro_recall:.2%}")
    print(f"Macro Recall@5: {macro_recall:.2%}")

    # Save report
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "version": "V1",
        "method": "BM25 + Vector + Reciprocal Rank Fusion",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_chunks": len(documents),
        "golden_questions": len(questions),
        "answerable_questions": len(answerable),
        "refusal_questions_excluded": len(refusal),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dimensions": embedding_model.dimension,
        "embedding_device": "cpu",
        "document_prefix": "passage:",
        "query_prefix": "query:",
        "normalized_embeddings": True,
        "bm25_candidate_k": TOP_K,
        "vector_candidate_k": TOP_K,
        "final_top_k": TOP_K,
        "rrf_k": RRF_K,
        "zero_score_bm25_results_filtered": True,
        "reranker": None,
        "hybrid_search": True,
        "query_rewriting": False,
        "neighbor_expansion": False,
        "micro_recall_at_5": micro_recall,
        "macro_recall_at_5": macro_recall,
        "total_hits": total_hits,
        "total_expected": total_expected,
        "results": results,
    }

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print(f"\nEvidence saved: {REPORT_FILE}")


if __name__ == "__main__":
    main()
