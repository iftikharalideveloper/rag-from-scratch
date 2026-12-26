
import sys

from sentence_transformers import CrossEncoder

from corpus import load_corpus
from embeddings.local import LocalEmbeddingModel
from retrieval.vector import build_vector_index
from gemini import create_gemini_client
from pipeline import run_rag_pipeline


EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
RERANKER_MODEL_NAME = "Horizon-Labs/multilingual-reranker-small"

RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5


def initialize_rag():
    """Load corpus and initialize all RAG components once."""

    print("\nInitializing TechMart RAG...")
    print("Loading corpus...")

    documents = load_corpus()

    if not documents:
        raise ValueError("Corpus is empty. No documents were loaded.")

    print(f"Loaded {len(documents)} chunks.")

    print("Loading embedding model...")
    embedding_model = LocalEmbeddingModel(
        model_name=EMBEDDING_MODEL_NAME
    )

    print("Building vector index...")
    vector_index = build_vector_index(
        documents,
        embedding_model
    )

    print("Loading reranker...")
    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        device="cpu"
    )

    print("Connecting to Gemini...")
    gemini_client = create_gemini_client()

    print("\nTechMart RAG is ready.")
    return (
        documents,
        vector_index,
        embedding_model,
        reranker,
        gemini_client,
    )


def display_response(result):
    """Display the structured RAG response."""

    response = result["response"]

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(response.answer)

    print("\nREFUSAL STATUS")
    print("Yes" if response.is_refusal else "No")

    print("\nCITATIONS")

    if response.citations:
        for citation in response.citations:
            print(f"- {citation}")
    else:
        print("No citations.")

    usage = result.get("usage")

    if usage:
        print("\nTOKEN USAGE")
        print(f"Input tokens:  {usage.get('input_tokens', 0)}")
        print(f"Output tokens: {usage.get('output_tokens', 0)}")

    print("=" * 60)


def main():
    try:
        (
            documents,
            vector_index,
            embedding_model,
            reranker,
            gemini_client,
        ) = initialize_rag()

    except Exception as error:
        print(f"\nInitialization failed: {error}")
        sys.exit(1)

    print("\nAsk questions about TechMart.")
    print("Type 'exit' or 'quit' to close the application.")

    while True:
        try:
            query = input("\nYou: ").strip()

            if query.lower() in {"exit", "quit"}:
                print("TechMart RAG closed.")
                break

            if not query:
                continue

            result = run_rag_pipeline(
                query=query,
                documents=documents,
                vector_index=vector_index,
                embedding_model=embedding_model,
                reranker=reranker,
                gemini_client=gemini_client,
                retrieval_top_k=RETRIEVAL_TOP_K,
                final_top_k=FINAL_TOP_K,
                include_usage=True,
            )

            display_response(result)

        except KeyboardInterrupt:
            print("\nTechMart RAG closed.")
            break

        except Exception as error:
            print(f"\nUnable to process this question: {error}")


if __name__ == "__main__":
    main()
