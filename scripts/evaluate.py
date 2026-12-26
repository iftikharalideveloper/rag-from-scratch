import json
import sys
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

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER_MODEL_NAME = "Horizon-Labs/multilingual-reranker-small"

RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5


# --------------------------------------------------
# Load and Validate Golden Dataset
# --------------------------------------------------


def load_golden_dataset() -> list[dict]:
    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(f"Golden dataset not found: {GOLDEN_FILE}")

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Golden dataset must be a non-empty list")

    question_ids = set()

    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("Every golden question must be a dictionary")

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
            raise ValueError(f"Duplicate question ID: {question_id}")

        question_ids.add(question_id)

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {question_id} is empty")

        if not isinstance(expected_ids, list) or not all(
            isinstance(chunk_id, str) and chunk_id.strip() for chunk_id in expected_ids
        ):
            raise ValueError(f"Invalid expected_chunk_ids for question {question_id}")

        if not isinstance(expected_refusal, bool):
            raise ValueError(f"Invalid expected_refusal for question {question_id}")

        if expected_refusal and expected_ids:
            raise ValueError(
                f"Refusal question {question_id} cannot have expected chunks"
            )

        if not expected_refusal and not expected_ids:
            raise ValueError(f"Answerable question {question_id} needs expected chunks")

    return questions


# --------------------------------------------------
# Evaluation
# --------------------------------------------------


def main() -> None:

    print("\n========== LOADING GOLDEN DATASET ==========")

    questions = load_golden_dataset()

    answerable_questions = [item for item in questions if not item["expected_refusal"]]

    refusal_questions = [item for item in questions if item["expected_refusal"]]

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {len(answerable_questions)}")
    print(f"Refusal questions excluded: {len(refusal_questions)}")

    # Load complete corpus
    print("\n========== LOADING CORPUS ==========")

    documents = load_corpus()

    print(f"Total corpus documents: {len(documents)}")

    corpus_chunk_ids = {document["chunk_id"] for document in documents}

    # Verify all expected chunks exist
    for item in answerable_questions:
        for expected_id in item["expected_chunk_ids"]:
            if expected_id not in corpus_chunk_ids:
                raise ValueError(f"Expected chunk not found in corpus: {expected_id}")

    print("Golden chunk references: VALID")

    # Initialize embedding model once
    print("\n========== LOADING EMBEDDING MODEL ==========")

    embedding_model = LocalEmbeddingModel(model_name=EMBEDDING_MODEL_NAME)

    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimensions: {embedding_model.dimension}")

    # Build vector index once
    print("\n========== BUILDING VECTOR INDEX ==========")

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    print(f"Vector shape: {vector_index['vectors'].shape}")

    # Initialize reranker once
    print("\n========== LOADING RERANKER ==========")

    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        device="cpu",
    )

    print(f"Reranker model: {RERANKER_MODEL_NAME}")

    # Run retrieval evaluation
    print("\n========== RUNNING RECALL@5 EVALUATION ==========")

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

        retrieved_ids = {
            document["chunk_id"] for document in result["retrieved_documents"]
        }

        found_ids = expected_ids.intersection(retrieved_ids)

        missed_ids = expected_ids - retrieved_ids

        hits = len(found_ids)
        expected_count = len(expected_ids)

        recall = hits / expected_count

        total_hits += hits
        total_expected += expected_count

        question_recalls.append(recall)

        results.append(
            {
                "id": question_id,
                "question": query,
                "expected_chunk_ids": sorted(expected_ids),
                "retrieved_chunk_ids": [
                    document["chunk_id"] for document in result["retrieved_documents"]
                ],
                "found_chunk_ids": sorted(found_ids),
                "missed_chunk_ids": sorted(missed_ids),
                "hits": hits,
                "expected": expected_count,
                "recall_at_5": recall,
            }
        )

        print(
            f"Question {question_id:02d}: "
            f"Recall@5 = {recall:.2%} "
            f"({hits}/{expected_count})"
        )

    # Aggregate metrics
    micro_recall = total_hits / total_expected

    macro_recall = sum(question_recalls) / len(question_recalls)

    # Results table
    print("\n========== RECALL@5 RESULTS TABLE ==========")

    print(
        f"{'ID':<5}"
        f"{'HITS':<10}"
        f"{'EXPECTED':<12}"
        f"{'RECALL@5':<12}"
        f"MISSED CHUNKS"
    )

    print("-" * 75)

    for result in results:

        missed = ", ".join(result["missed_chunk_ids"]) or "-"

        print(
            f"{result['id']:<5}"
            f"{result['hits']:<10}"
            f"{result['expected']:<12}"
            f"{result['recall_at_5']:<12.2%}"
            f"{missed}"
        )

    # Final report
    print("\n========== FINAL EVALUATION ==========")

    print(f"Evaluated questions: {len(results)}")
    print(f"Expected relevant chunks: {total_expected}")
    print(f"Retrieved relevant chunks: {total_hits}")

    print(f"Micro Recall@5: {micro_recall:.2%}")
    print(f"Macro Recall@5: {macro_recall:.2%}")

    print(
        "\nRefusal questions were excluded from Recall@5. "
        "They require separate generation/refusal evaluation."
    )


if __name__ == "__main__":
    main()
