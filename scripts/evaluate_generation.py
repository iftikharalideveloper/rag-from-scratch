
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sentence_transformers import CrossEncoder

from corpus import load_corpus
from embeddings.local import LocalEmbeddingModel
from retrieval.vector import build_vector_index
from gemini import create_gemini_client
from pipeline import run_rag_pipeline


GOLDEN_FILE = PROJECT_ROOT / "golden.json"
RESULTS_FILE = PROJECT_ROOT / "generation_results.json"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER_MODEL_NAME = "Horizon-Labs/multilingual-reranker-small"

# Retry these question IDs even if an earlier request succeeded.
# Keep empty after completing the required retries.
FORCE_RETRY_IDS = set()


def load_golden_questions() -> list[dict]:
    with GOLDEN_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "golden.json must contain a non-empty list"
        )

    return questions


def load_existing_results() -> list[dict]:
    if not RESULTS_FILE.exists():
        print("No previous results found. Starting fresh.")
        return []

    with RESULTS_FILE.open("r", encoding="utf-8") as file:
        results = json.load(file)

    if not isinstance(results, list):
        raise ValueError(
            "Existing generation_results.json must contain a list"
        )

    return results


def save_results(results: list[dict]) -> None:
    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )


def is_placeholder_answer(answer) -> bool:
    if not isinstance(answer, str):
        return True

    normalized = answer.strip().lower()

    placeholders = {
        "",
        "...",
        "…",
        "n/a",
        "none",
        "null",
    }

    return normalized in placeholders


def evaluate():
    print("Loading golden questions...")
    questions = load_golden_questions()

    print(f"Golden questions: {len(questions)}")

    print("\nLoading existing results...")
    results = load_existing_results()

    # Keep only the latest record for each question ID.
    results_by_id = {}

    for item in results:
        if isinstance(item, dict) and "id" in item:
            results_by_id[item["id"]] = item

    successful_ids = {
        item["id"]
        for item in results
        if item.get("error") is None
    }

    failed_ids = {
        item["id"]
        for item in results
        if item.get("error") is not None
    }

    print(
        f"Previously successful requests: "
        f"{len(successful_ids)}"
    )
    print(
        f"Previously failed requests: "
        f"{len(failed_ids)}"
    )

    print(
        f"Force retry question IDs: "
        f"{sorted(FORCE_RETRY_IDS)}"
    )

    print("\nLoading TechMart corpus...")
    documents = load_corpus()

    print(f"Corpus chunks: {len(documents)}")

    print("\nLoading embedding model...")
    embedding_model = LocalEmbeddingModel(
        EMBEDDING_MODEL_NAME
    )

    print("\nBuilding vector index...")
    vector_index = build_vector_index(
        documents,
        embedding_model,
    )

    print("\nLoading reranker...")
    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        device="cpu",
    )

    print("\nCreating Gemini client...")
    gemini_client = create_gemini_client()

    for index, question_data in enumerate(
        questions,
        start=1,
    ):
        question_id = question_data["id"]

        existing_record = results_by_id.get(question_id)

        # Skip previously successful questions,
        # except IDs explicitly selected for retry.
        if (
            existing_record is not None
            and existing_record.get("error") is None
            and question_id not in FORCE_RETRY_IDS
        ):
            print(
                f"\n[{index}/{len(questions)}] "
                f"Question {question_id} already completed. "
                f"Skipping."
            )
            continue

        if question_id in FORCE_RETRY_IDS:
            print(
                f"\n[{index}/{len(questions)}] "
                f"Force retrying question {question_id}..."
            )

        elif existing_record is not None:
            print(
                f"\n[{index}/{len(questions)}] "
                f"Retrying failed question {question_id}..."
            )

        else:
            print(
                f"\n[{index}/{len(questions)}] "
                f"Question ID: {question_id}"
            )

        query = question_data["question"]
        expected_refusal = question_data["expected_refusal"]

        print(f"Question: {query}")

        try:
            result = run_rag_pipeline(
                query=query,
                documents=documents,
                vector_index=vector_index,
                embedding_model=embedding_model,
                reranker=reranker,
                gemini_client=gemini_client,
                retrieval_top_k=10,
                final_top_k=5,
                include_usage=True,
            )

            response = result["response"]
            usage = result["usage"]

            actual_refusal = response.is_refusal

            refusal_correct = (
                actual_refusal == expected_refusal
            )

            citations = response.citations

            retrieved_chunk_ids = {
                document["chunk_id"]
                for document in result["context_documents"]
            }

            # A citation must exist in the retrieved context.
            # An empty citation list is not valid for an
            # answerable question.
            citation_valid = (
                len(citations) > 0
                and all(
                    citation in retrieved_chunk_ids
                    for citation in citations
                )
            )

            # Citation presence is evaluated independently
            # of refusal classification.
            citation_present = len(citations) > 0

            record = {
                "id": question_id,
                "question": query,
                "expected_refusal": expected_refusal,
                "actual_refusal": actual_refusal,
                "refusal_correct": refusal_correct,
                "answer": response.answer,
                "citations": citations,
                "citation_valid": citation_valid,
                "citation_present": citation_present,
                "usage": usage,
                "error": None,
            }

            print(f"Answer:           {response.answer}")
            print(f"Refusal expected: {expected_refusal}")
            print(f"Refusal actual:   {actual_refusal}")
            print(f"Refusal correct:  {refusal_correct}")
            print(f"Citations:        {citations}")
            print(f"Citation valid:   {citation_valid}")
            print(f"Citation present: {citation_present}")
            print(f"Token usage:      {usage}")

            if is_placeholder_answer(response.answer):
                print(
                    "WARNING: Gemini returned a placeholder answer."
                )

        except Exception as exc:
            record = {
                "id": question_id,
                "question": query,
                "expected_refusal": expected_refusal,
                "actual_refusal": None,
                "refusal_correct": None,
                "answer": None,
                "citations": [],
                "citation_valid": False,
                "citation_present": False,
                "usage": None,
                "error": str(exc),
            }

            print(f"ERROR: {exc}")

        # Replace the previous record for this question.
        # This prevents duplicate question IDs.
        results_by_id[question_id] = record

        # Preserve golden.json order in the saved results.
        results = [
            results_by_id[item["id"]]
            for item in questions
            if item["id"] in results_by_id
        ]

        # Save after every question to protect progress.
        save_results(results)

        print(f"Saved results: {len(results)}")

    # Rebuild the final results in golden.json order.
    results = [
        results_by_id[item["id"]]
        for item in questions
        if item["id"] in results_by_id
    ]

    # Successful request means no API/pipeline exception.
    successful_requests = [
        item for item in results
        if item.get("error") is None
    ]

    failed_requests = [
        item for item in results
        if item.get("error") is not None
    ]

    # A usable response must contain a meaningful answer.
    usable_responses = [
        item for item in successful_requests
        if not is_placeholder_answer(item.get("answer"))
    ]

    # Refusal classification is evaluated only on usable responses.
    refusal_results = [
        item for item in usable_responses
        if item["expected_refusal"] is True
    ]

    refusal_correct = sum(
        item["refusal_correct"] is True
        for item in refusal_results
    )

    overall_correct = sum(
        item["refusal_correct"] is True
        for item in usable_responses
    )

    # Answerable questions only.
    answerable_results = [
        item for item in usable_responses
        if item["expected_refusal"] is False
    ]

    answerable_citations_present = sum(
        item["citation_present"] is True
        for item in answerable_results
    )

    answerable_citations_valid = sum(
        item["citation_valid"] is True
        for item in answerable_results
    )

    usage_records = [
        item["usage"]
        for item in successful_requests
        if isinstance(item.get("usage"), dict)
        and isinstance(
            item["usage"].get("input_tokens"),
            int,
        )
        and isinstance(
            item["usage"].get("output_tokens"),
            int,
        )
    ]

    total_input_tokens = sum(
        item["input_tokens"]
        for item in usage_records
    )

    total_output_tokens = sum(
        item["output_tokens"]
        for item in usage_records
    )

    print("\n" + "=" * 55)
    print("GENERATION EVALUATION SUMMARY")
    print("=" * 55)

    print(f"Total golden questions: {len(questions)}")
    print(f"Saved result records: {len(results)}")

    print(
        f"\nSuccessful API requests: "
        f"{len(successful_requests)}"
    )
    print(
        f"Failed API requests: "
        f"{len(failed_requests)}"
    )

    print(
        f"Usable generated responses: "
        f"{len(usable_responses)}"
    )

    print(
        f"Placeholder/empty responses: "
        f"{len(successful_requests) - len(usable_responses)}"
    )

    if usable_responses:
        print(
            f"\nOverall refusal classification: "
            f"{overall_correct}/{len(usable_responses)}"
        )

    if refusal_results:
        print(
            f"Refusal accuracy: "
            f"{refusal_correct}/{len(refusal_results)}"
        )

    if answerable_results:
        print(
            f"Answerable responses with citations: "
            f"{answerable_citations_present}/"
            f"{len(answerable_results)}"
        )

        print(
            f"Answerable responses with valid citation IDs: "
            f"{answerable_citations_valid}/"
            f"{len(answerable_results)}"
        )

    print(
        f"\nUsage records available: "
        f"{len(usage_records)}"
    )
    print(f"Total input tokens: {total_input_tokens}")
    print(f"Total output tokens: {total_output_tokens}")

    print(
        f"Input + output tokens: "
        f"{total_input_tokens + total_output_tokens}"
    )

    if failed_requests:
        print("\nFailed question IDs:")

        for item in failed_requests:
            print(
                f"Question {item['id']}: "
                f"{item['error']}"
            )

    print(
        f"\nDetailed results saved to: "
        f"{RESULTS_FILE}"
    )


if __name__ == "__main__":
    evaluate()
