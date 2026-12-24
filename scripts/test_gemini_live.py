from gemini import create_gemini_client, generate_response
from prompts import build_rag_messages


def main():
    documents = []

    query = "What is TechMart's exact refund processing time?"

    messages = build_rag_messages(query, documents)

    client = create_gemini_client()
    response = generate_response(client, messages)

    print("\nGemini Live Refusal Test")
    print("-----------------------")
    print(response.model_dump_json(indent=2))

    print("\nVerification:")
    print("Is refusal:", response.is_refusal)
    print("Citations:", response.citations)


if __name__ == "__main__":
    main()