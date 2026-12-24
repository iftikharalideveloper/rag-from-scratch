import pytest

from retrieval.query_rewriter import rewrite_query


def test_rewrite_normal_query():
    result = rewrite_query("Laptop for daily use")

    assert result["original_query"] == "Laptop for daily use"
    assert result["rewritten_query"] == "laptop for daily use"


def test_rewrite_gaming_query():
    result = rewrite_query("I need a gaming laptop")

    assert result["rewritten_query"] == (
        "i need a gaming laptop gaming performance graphics"
    )


def test_rewrite_programming_query():
    result = rewrite_query("Programming laptop")

    assert result["rewritten_query"] == (
        "programming laptop software development coding developer tools"
    )


def test_rewrite_preserves_original_query():
    query = "  Gaming Laptop  "

    result = rewrite_query(query)

    assert result["original_query"] == "Gaming Laptop"


def test_rewrite_removes_extra_whitespace():
    result = rewrite_query("   Laptop for daily use   ")

    assert result["original_query"] == "Laptop for daily use"


@pytest.mark.parametrize("query", ["", "   ", "\n", "\t"])
def test_rewrite_rejects_empty_query(query):
    with pytest.raises(ValueError):
        rewrite_query(query)


@pytest.mark.parametrize("query", [None, 123, [], {}])
def test_rewrite_rejects_non_string_query(query):
    with pytest.raises(ValueError):
        rewrite_query(query)


def test_rewrite_is_case_insensitive():
    result = rewrite_query("GAMING Laptop")

    assert "gaming performance" in result["rewritten_query"]
    assert "graphics" in result["rewritten_query"]


def test_rewrite_uses_word_boundary():
    result = rewrite_query("gamingchair laptop")

    assert result["rewritten_query"] == "gamingchair laptop"


def test_rewrite_does_not_duplicate_existing_terms():
    result = rewrite_query("gaming laptop with graphics")

    assert result["rewritten_query"].count("graphics") == 1


def test_rewrite_expands_multiple_keywords():
    result = rewrite_query("gaming programming laptop")

    rewritten = result["rewritten_query"]

    assert "gaming performance" in rewritten
    assert "graphics" in rewritten
    assert "software development" in rewritten
    assert "coding" in rewritten
    assert "developer tools" in rewritten
