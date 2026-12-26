
import os
import json

from dotenv import load_dotenv
from google import genai
from schemas import RAGResponse


def create_gemini_client(api_key: str | None = None):
    load_dotenv()

    if api_key is None:
        api_key = os.getenv("GEMINI_API_KEY")

    if not isinstance(api_key, str) or not api_key.strip():
        raise RuntimeError("GEMINI_API_KEY is missing or empty")

    return genai.Client(api_key=api_key.strip())


def extract_usage(response) -> dict:
    """
    Extract token usage from a Gemini Interactions API response.
    Missing usage fields are represented as None.
    """

    usage = getattr(response, "usage", None)

    if usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

    def read_value(field):
        if isinstance(usage, dict):
            return usage.get(field)

        return getattr(usage, field, None)

    return {
        "input_tokens": read_value("total_input_tokens"),
        "output_tokens": read_value("total_output_tokens"),
        "total_tokens": read_value("total_tokens"),
    }


def generate_response(
    client,
    messages: list[dict],
    return_usage: bool = False,
) -> RAGResponse | tuple[RAGResponse, dict]:

    if not isinstance(return_usage, bool):
        raise ValueError("return_usage must be a boolean")

    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be a non-empty list")

    system_messages = []
    user_messages = []

    for message in messages:
        if (
            not isinstance(message, dict)
            or message.get("role") not in ("system", "user")
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError("Every message must have a valid role and content")

        if message["role"] == "system":
            system_messages.append(message["content"].strip())
        else:
            user_messages.append(message["content"].strip())

    if not user_messages:
        raise ValueError("At least one user message is required")

    load_dotenv()

    model = os.getenv("GEMINI_MODEL")

    if not model or not model.strip():
        raise RuntimeError("GEMINI_MODEL is missing or empty")

    system_instruction = "\n\n".join(system_messages)
    user_input = "\n\n".join(user_messages)

    response = client.interactions.create(
        model=model.strip(),
        system_instruction=system_instruction,
        input=user_input,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": RAGResponse.model_json_schema(),
        },
    )

    output_text = getattr(response, "output_text", None)

    if not isinstance(output_text, str) or not output_text.strip():
        raise ValueError("Gemini returned an empty response")

    try:
        parsed_response = RAGResponse.model_validate_json(output_text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ValueError("Gemini returned an invalid RAG response") from exc

    if not return_usage:
        return parsed_response

    usage = extract_usage(response)

    return parsed_response, usage
