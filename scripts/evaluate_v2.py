
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from sentence_transformers import CrossEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from corpus import load_corpus
from embeddings.local import LocalEmbeddingModel
from retrieval.vector import build_vector_index
from pipeline import retrieve_documents


# --------------------------------------------------
# Configuration
# --------------------------------------------------

GOLDEN_FILE = ROOT_DIR / "golden.json"

REPORT_DIR = ROOT_DIR / "reports" / "assignment-6"
REPORT_FILE = REPORT_DIR / "v2-reranking.json"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER_MODEL_NAME = "Horizon-Labs/multilingual-reranker-small"

RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5
RRF_CONSTANT = 60


# --------------------------------------------------
# Load and Validate Golden Dataset
# --------------------------------------------------

def load_golden_dataset() -> list[dict]:

    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_FILE}"
        )

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Golden dataset must be a non-empty list"
        )

    question_ids = set()

    for item in questions:

        if not isinstance(item, dict):
            raise ValueError(
                "Every golden question must be a dictionary"
            )

        question_id = item.get("id")
        question = item.get("question")
        expected_ids = item.get("expected_chunk_ids")
        expected_refusal = item.get("expected_refusal")

        if (
            not isinstance(question_id, int)
            or isinstance(question_id, bool)
            or question_id <= 0
        ):
            raise ValueError("Invalid question ID")

        if question_id in question_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        question_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Question {question_id} is empty"
            )

        if not isinstance(expected_ids, list) or not all(
            isinstance(chunk_id, str) and chunk_id.strip()
            for chunk_id in expected_ids
        ):
            raise ValueError(
                f"Invalid expected_chunk_ids for question {question_id}"
            )

        if not isinstance(expected_refusal, bool):
            raise ValueError(
                f"Invalid expected_refusal for question {question_id}"
            )

        if expected_refusal and expected_ids:
            raise ValueError(
                f"Refusal question {question_id} cannot have expected chunks"
            )

        if not expected_refusal and not expected_ids:
            raise ValueError(
                f"Answerable question {question_id} needs expected chunks"
            )

    return questions


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def main() -> None:

    print("\n========== LOADING GOLDEN DATASET ==========")

    questions = load_golden_dataset()

    answerable_questions = [
        item for item in questions
        if not item["expected_refusal"]
    ]

    refusal_questions = [
        item for item in questions
        if item["expected_refusal"]
    ]

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {len(answerable_questions)}")
    print(f"Refusal questions excluded: {len(refusal_questions)}")

    # Load corpus
    print("\n========== LOADING CORPUS ==========")

    documents = load_corpus()

    print(f"Total corpus documents: {len(documents)}")

    corpus_chunk_ids = {
        document["chunk_id"] for document in documents
    }

    for item in answerable_questions:
        for expected_id in item["expected_chunk_ids"]:
            if expected_id not in corpus_chunk_ids:
                raise ValueError(
                    f"Expected chunk not found: {expected_id}"
                )

    print("Golden chunk references: VALID")

    # Load embedding model
    print("\n========== LOADING EMBEDDING MODEL ==========")

    embedding_model = LocalEmbeddingModel(
        model_name=EMBEDDING_MODEL_NAME
    )

    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimensions: {embedding_model.dimension}")

    # Build vector index
    print("\n========== BUILDING VECTOR INDEX ==========")

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    print(f"Vector shape: {vector_index['vectors'].shape}")

    # Load CrossEncoder
    print("\n========== LOADING RERANKER ==========")

    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        device="cpu",
    )

    print(f"Reranker model: {RERANKER_MODEL_NAME}")

    # Run evaluation
    print("\n========== RUNNING V2 RECALL@5 EVALUATION ==========")

    total_expected = 0
    total_hits = 0
    question_recalls = []

    results = []

    for item in answerable_questions:

        question_id = item["id"]
        query = item["question"]
        expected_ids = set(item["expected_chunk_ids"])

        result = retrieve_documents(
            query=query,
            documents=documents,
            vector_index=vector_index,
            embedding_model=embedding_model,
            reranker=reranker,
            retrieval_top_k=RETRIEVAL_TOP_K,
            final_top_k=FINAL_TOP_K,
        )

        # Preserve the original evaluator's Recall@5 methodology.
        # Do NOT use context_documents for the Recall@5 calculation.
        retrieved_documents = result["retrieved_documents"]

        retrieved_ids = {
            document["chunk_id"]
            for document in retrieved_documents
        }

        found_ids = expected_ids.intersection(retrieved_ids)
        missed_ids = expected_ids - retrieved_ids

        hits = len(found_ids)
        expected_count = len(expected_ids)
        recall = hits / expected_count

        total_hits += hits
        total_expected += expected_count

        question_recalls.append(recall)

        reranked_results = []

        for document in retrieved_documents:
            reranked_results.append({
                "chunk_id": document["chunk_id"],
                "rerank_score": float(
                    document["rerank_score"]
                ) if "rerank_score" in document else None,
            })

        results.append({
            "id": question_id,
            "question": query,
            "rewritten_query": result["rewritten_query"],
            "expected_chunk_ids": sorted(expected_ids),
            "retrieved_chunk_ids": [
                document["chunk_id"]
                for document in retrieved_documents
            ],
            "reranked_results": reranked_results,
            "found_chunk_ids": sorted(found_ids),
            "missed_chunk_ids": sorted(missed_ids),
            "hits": hits,
            "expected": expected_count,
            "recall_at_5": recall,
        })

        print(
            f"Question {question_id:02d}: "
            f"Recall@5 = {recall:.2%} "
            f"({hits}/{expected_count})"
        )

    # Aggregate metrics
    micro_recall = total_hits / total_expected

    macro_recall = (
        sum(question_recalls) / len(question_recalls)
    )

    # Build evidence report
    report = {
        "evaluation": "Assignment 6 - V2 Full Pipeline",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration": {
            "corpus_chunks": len(documents),
            "golden_questions": len(questions),
            "answerable_questions": len(answerable_questions),
            "refusal_questions_excluded": len(refusal_questions),

            "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_dimensions": embedding_model.dimension,

            "reranker_model": RERANKER_MODEL_NAME,
            "reranker_device": "cpu",

            "bm25_enabled": True,
            "vector_search_enabled": True,
            "rrf_enabled": True,
            "rrf_constant": RRF_CONSTANT,

            "retrieval_top_k": RETRIEVAL_TOP_K,
            "hybrid_candidates_before_neighbor_expansion": RETRIEVAL_TOP_K,
            "final_top_k": FINAL_TOP_K,

            "query_rewriting": True,
            "retrieval_uses": "rewritten query",
            "reranking_uses": "original query",

            "neighbor_expansion": True,
            "neighbor_strategy": "previous, current, next",

            "filters": "None; no restrictive filters applied",

            "recall_metric_uses": "retrieved_documents only",
            "context_documents_used_for_recall": False,
        },

        "metrics": {
            "evaluated_questions": len(results),
            "expected_relevant_chunks": total_expected,
            "retrieved_relevant_chunks": total_hits,
            "micro_recall_at_5": micro_recall,
            "macro_recall_at_5": macro_recall,
        },

        "results": results,

        "refusal_question_ids_excluded": [
            item["id"] for item in refusal_questions
        ],
    }

    # Save evidence
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Print final results
    print("\n========== V2 FINAL EVALUATION ==========")

    print(f"Evaluated questions: {len(results)}")
    print(f"Expected relevant chunks: {total_expected}")
    print(f"Retrieved relevant chunks: {total_hits}")

    print(f"Micro Recall@5: {micro_recall:.2%}")
    print(f"Macro Recall@5: {macro_recall:.2%}")

    print("\n========== EVIDENCE SAVED ==========")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
