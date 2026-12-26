
import sys
import json
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from corpus import load_corpus
from embeddings.local import LocalEmbeddingModel
from retrieval.bm25 import build_bm25_index, search_bm25
from retrieval.vector import build_vector_index, search_vector
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import rerank_documents


# ============================================================
# CONFIGURATION
# ============================================================

GOLDEN_FILE = PROJECT_ROOT / "golden.json"

TOP_K = 10
FINAL_TOP_K = 5
RRF_K = 60

RERANKER_MODEL = "Horizon-Labs/multilingual-reranker-small"


# ============================================================
# LOAD GOLDEN DATASET
# ============================================================

def load_golden_questions():
    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(
            f"Golden dataset not found: {GOLDEN_FILE}"
        )

    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        questions = data.get("questions")
    else:
        questions = data

    if not isinstance(questions, list):
        raise ValueError(
            "golden.json must contain a list of questions "
            "or an object with a 'questions' list."
        )

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Invalid question entry.")

        if "id" not in question:
            raise ValueError("Question is missing id.")

        if not isinstance(question.get("question"), str):
            raise ValueError(
                f"Question {question['id']} has invalid question text."
            )

        if not isinstance(question.get("expected_refusal"), bool):
            raise ValueError(
                f"Question {question['id']} has invalid expected_refusal."
            )

        expected_ids = question.get("expected_chunk_ids")

        if not isinstance(expected_ids, list):
            raise ValueError(
                f"Question {question['id']} has invalid expected_chunk_ids."
            )

        if question["expected_refusal"] and expected_ids:
            raise ValueError(
                f"Refusal question {question['id']} "
                "must not have expected chunk IDs."
            )

        if not question["expected_refusal"] and not expected_ids:
            raise ValueError(
                f"Answerable question {question['id']} "
                "must have expected chunk IDs."
            )

    return questions


# ============================================================
# CORPUS LOOKUP
# ============================================================

def build_corpus_lookup(all_documents):
    corpus_by_id = {}
    grouped = {}

    for document in all_documents:
        chunk_id = document.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Corpus document is missing chunk_id."
            )

        if chunk_id in corpus_by_id:
            raise ValueError(
                f"Duplicate chunk_id: {chunk_id}"
            )

        corpus_by_id[chunk_id] = document

        document_id = document.get("document_id")

        if document_id is None:
            document_id = f"independent:{chunk_id}"

        chunk_index = document.get("chunk_index", 0)

        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            raise ValueError(
                f"Invalid chunk_index for {chunk_id}: {chunk_index}"
            )

        grouped.setdefault(document_id, {})

        if chunk_index in grouped[document_id]:
            raise ValueError(
                f"Duplicate chunk_index {chunk_index} "
                f"inside document {document_id}"
            )

        grouped[document_id][chunk_index] = document

    return corpus_by_id, grouped


# ============================================================
# NEIGHBOR CONTEXT
# ============================================================

def add_neighbor_context(documents, corpus_by_id, grouped):
    expanded = []

    for candidate in documents:
        chunk_id = candidate.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Retrieved candidate is missing chunk_id."
            )

        original_doc = corpus_by_id.get(chunk_id)

        if original_doc is None:
            raise ValueError(
                f"Retrieved chunk not found: {chunk_id}"
            )

        document_id = original_doc.get("document_id")

        # Independent documents, such as products.
        if document_id is None:
            expanded_doc = {
                **original_doc,
                **candidate,
            }

            expanded_doc["original_text"] = original_doc["text"]
            expanded.append(expanded_doc)
            continue

        chunk_index = original_doc.get("chunk_index", 0)
        document_chunks = grouped[document_id]

        parts = []

        previous = document_chunks.get(chunk_index - 1)

        if previous is not None:
            parts.append(previous["text"])

        parts.append(original_doc["text"])

        following = document_chunks.get(chunk_index + 1)

        if following is not None:
            parts.append(following["text"])

        expanded_doc = {
            **original_doc,
            **candidate,
        }

        expanded_doc["original_text"] = original_doc["text"]
        expanded_doc["text"] = "\n\n".join(parts)

        expanded.append(expanded_doc)

    return expanded


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(results, expected_ids):
    retrieved_ids = {
        document["chunk_id"]
        for document in results
    }

    expected_ids = set(expected_ids)

    found_ids = retrieved_ids.intersection(expected_ids)

    recall = len(found_ids) / len(expected_ids)

    return {
        "found": len(found_ids),
        "expected": len(expected_ids),
        "recall": recall,
        "missing": sorted(expected_ids - retrieved_ids),
    }


# ============================================================
# DISPLAY
# ============================================================

def print_question_results(question, baseline, neighbor):
    print("\n" + "=" * 90)
    print(f"Q{question['id']}: {question['question']}")
    print("=" * 90)

    print(
        f"Baseline: {baseline['found']}/{baseline['expected']} "
        f"({baseline['recall']:.2%})"
    )

    print(
        f"Neighbor: {neighbor['found']}/{neighbor['expected']} "
        f"({neighbor['recall']:.2%})"
    )

    difference = neighbor["recall"] - baseline["recall"]

    print(f"Difference: {difference:+.2%}")

    if difference > 0:
        print("Result: IMPROVED")
    elif difference < 0:
        print("Result: REGRESSED")
    else:
        print("Result: UNCHANGED")

    if baseline["missing"]:
        print(f"Baseline missing: {baseline['missing']}")

    if neighbor["missing"]:
        print(f"Neighbor missing: {neighbor['missing']}")


def print_summary(label, results):
    total_found = sum(item["found"] for item in results)
    total_expected = sum(item["expected"] for item in results)

    micro_recall = total_found / total_expected

    macro_recall = mean(
        item["recall"]
        for item in results
    )

    print(f"\n{label}")
    print("-" * 60)
    print(f"Relevant chunks retrieved: {total_found}/{total_expected}")
    print(f"Micro Recall@5: {micro_recall:.2%}")
    print(f"Macro Recall@5: {macro_recall:.2%}")

    return micro_recall, macro_recall


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("Loading golden dataset...")

    questions = load_golden_questions()

    answerable_questions = [
        question
        for question in questions
        if not question["expected_refusal"]
    ]

    refusal_questions = [
        question
        for question in questions
        if question["expected_refusal"]
    ]

    print(f"Total questions: {len(questions)}")
    print(f"Answerable questions: {len(answerable_questions)}")
    print(f"Refusal questions: {len(refusal_questions)}")

    # 1. Load corpus
    print("\nLoading corpus...")

    documents = load_corpus()

    print(f"Corpus documents: {len(documents)}")

    corpus_by_id, grouped = build_corpus_lookup(documents)

    print(f"Unique chunk IDs: {len(corpus_by_id)}")
    print(f"Document groups: {len(grouped)}")

    # Validate golden references.
    corpus_ids = set(corpus_by_id)

    for question in answerable_questions:
        for chunk_id in question["expected_chunk_ids"]:
            if chunk_id not in corpus_ids:
                raise ValueError(
                    f"Golden question {question['id']} references "
                    f"unknown chunk: {chunk_id}"
                )

    # 2. Load embedding model
    print("\nLoading embedding model...")

    embedding_model = LocalEmbeddingModel()

    # 3. Build indexes
    print("\nBuilding vector index...")

    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    print("Building BM25 index...")

    bm25_index = build_bm25_index(documents)

    # 4. Load CrossEncoder
    print("\nLoading CrossEncoder...")

    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(
        RERANKER_MODEL,
        device="cpu",
    )

    # 5. Evaluate
    baseline_results = []
    neighbor_results = []

    for position, question in enumerate(
        answerable_questions,
        start=1,
    ):
        query = question["question"]
        expected = question["expected_chunk_ids"]

        print(
            f"\nEvaluating {position}/{len(answerable_questions)}: "
            f"Q{question['id']}"
        )

        # BM25
        bm25_results = search_bm25(
            bm25_index,
            documents,
            query,
            top_k=TOP_K,
        )

        # Vector
        vector_results = search_vector(
            vector_index,
            query,
            embedding_model,
            top_k=TOP_K,
        )

        # Hybrid
        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            vector_results,
            k=RRF_K,
        )

        candidates = hybrid_results[:TOP_K]

        # Baseline reranking
        baseline = rerank_documents(
            query,
            candidates,
            reranker,
            top_k=FINAL_TOP_K,
        )

        # Neighbor context reranking
        expanded_candidates = add_neighbor_context(
            candidates,
            corpus_by_id,
            grouped,
        )

        neighbor = rerank_documents(
            query,
            expanded_candidates,
            reranker,
            top_k=FINAL_TOP_K,
        )

        baseline_metric = calculate_metrics(
            baseline,
            expected,
        )

        neighbor_metric = calculate_metrics(
            neighbor,
            expected,
        )

        baseline_results.append(baseline_metric)
        neighbor_results.append(neighbor_metric)

        print_question_results(
            question,
            baseline_metric,
            neighbor_metric,
        )

    # 6. Final summary
    print("\n" + "=" * 90)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 90)

    baseline_micro, baseline_macro = print_summary(
        "BASELINE — ORIGINAL CHUNKS",
        baseline_results,
    )

    neighbor_micro, neighbor_macro = print_summary(
        "EXPERIMENT — NEIGHBOR CONTEXT",
        neighbor_results,
    )

    print("\n" + "=" * 90)
    print("COMPARISON")
    print("=" * 90)

    print(
        f"Micro Recall@5 improvement: "
        f"{neighbor_micro - baseline_micro:+.2%}"
    )

    print(
        f"Macro Recall@5 improvement: "
        f"{neighbor_macro - baseline_macro:+.2%}"
    )

    print(
        f"\nRefusal questions excluded from retrieval recall: "
        f"{len(refusal_questions)}"
    )

    print(
        "Refusal accuracy: NOT MEASURED "
        "(requires answer generation evaluation)."
    )


if __name__ == "__main__":
    main()
