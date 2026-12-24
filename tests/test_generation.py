
import pytest
from unittest.mock import Mock

from gemini import generate_response
from schemas import RAGResponse


@pytest.fixture(autouse=True)
def configure_model(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-helium")


def create_mock_client(output_text):
    client = Mock()
    client.interactions.create.return_value = Mock(
        output_text=output_text
    )
    return client


def test_generate_response_returns_valid_rag_response():
    client = create_mock_client(
        '{"answer":"Gaming laptop has 16GB RAM.",'
        '"citations":["chunk_1"],'
        '"is_refusal":false}'
    )

    result = generate_response(
        client,
        [
            {"role": "system", "content": "Follow the rules."},
            {"role": "user", "content": "Find a gaming laptop."},
        ],
    )

    assert isinstance(result, RAGResponse)
    assert result.answer == "Gaming laptop has 16GB RAM."
    assert result.citations == ["chunk_1"]
    assert result.is_refusal is False


def test_generate_response_uses_correct_request_format():
    client = create_mock_client(
        '{"answer":"Answer.",'
        '"citations":[],"is_refusal":true}'
    )

    generate_response(
        client,
        [
            {"role": "system", "content": "Follow the rules."},
            {"role": "user", "content": "Find a laptop."},
        ],
    )

    kwargs = client.interactions.create.call_args.kwargs

    assert kwargs["system_instruction"] == "Follow the rules."
    assert kwargs["input"] == "Find a laptop."


def test_generate_response_uses_structured_output_schema():
    client = create_mock_client(
        '{"answer":"Unknown.",'
        '"citations":[],"is_refusal":true}'
    )

    generate_response(
        client,
        [{"role": "user", "content": "Question"}],
    )

    kwargs = client.interactions.create.call_args.kwargs

    assert kwargs["response_format"] == {
        "type": "text",
        "mime_type": "application/json",
        "schema": RAGResponse.model_json_schema(),
    }


def test_generate_response_uses_configured_model(monkeypatch):
    client = create_mock_client(
        '{"answer":"Answer.",'
        '"citations":[],"is_refusal":true}'
    )

    monkeypatch.setenv("GEMINI_MODEL", "test-model")

    generate_response(
        client,
        [{"role": "user", "content": "Question"}],
    )

    kwargs = client.interactions.create.call_args.kwargs

    assert kwargs["model"] == "test-model"


def test_generate_response_rejects_invalid_json():
    client = create_mock_client("This is not JSON")

    with pytest.raises(ValueError):
        generate_response(
            client,
            [{"role": "user", "content": "Question"}],
        )


def test_generate_response_rejects_invalid_schema():
    client = create_mock_client(
        '{"answer":"","citations":[],"is_refusal":false}'
    )

    with pytest.raises(ValueError):
        generate_response(
            client,
            [{"role": "user", "content": "Question"}],
        )


def test_generate_response_rejects_empty_messages():
    client = Mock()

    with pytest.raises(ValueError):
        generate_response(client, [])
