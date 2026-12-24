
import pytest

from prompts import build_rag_messages


def sample_documents():
    return [
        {
            "chunk_id": "chunk_1",
            "text": "Gaming laptop with 16GB RAM and 512GB SSD.",
        },
        {
            "chunk_id": "chunk_2",
            "text": "Business laptop with 16GB RAM and 1TB SSD.",
        },
    ]


def test_returns_system_and_user_messages():
    messages = build_rag_messages(
        "Find a gaming laptop.",
        sample_documents(),
    )

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"


def test_system_message_contains_grounding_rules():
    messages = build_rag_messages(
        "Find a gaming laptop.",
        sample_documents(),
    )

    system_prompt = messages[0]["content"].lower()

    assert "context" in system_prompt
    assert "citation" in system_prompt
    assert "json" in system_prompt


def test_user_message_contains_original_query():
    query = "Find a gaming laptop."

    messages = build_rag_messages(query, sample_documents())

    assert query in messages[1]["content"]


def test_user_message_contains_retrieved_documents():
    messages = build_rag_messages(
        "Find a gaming laptop.",
        sample_documents(),
    )

    user_prompt = messages[1]["content"]

    assert "chunk_1" in user_prompt
    assert "chunk_2" in user_prompt
    assert "16GB RAM" in user_prompt


def test_empty_documents_are_allowed():
    messages = build_rag_messages(
        "Find a gaming laptop.",
        [],
    )

    assert len(messages) == 2
    assert messages[1]["content"]


def test_empty_query_is_rejected():
    with pytest.raises(ValueError):
        build_rag_messages("", sample_documents())


def test_invalid_document_is_rejected():
    documents = [{"chunk_id": "chunk_1"}]

    with pytest.raises(ValueError):
        build_rag_messages("Find a laptop.", documents)


def test_non_string_query_is_rejected():
    with pytest.raises(ValueError):
        build_rag_messages(123, sample_documents())
