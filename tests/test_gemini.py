
import pytest

import gemini


def test_missing_api_key_raises_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini, "load_dotenv", lambda: None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini.create_gemini_client()


def test_empty_api_key_raises_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setattr(gemini, "load_dotenv", lambda: None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini.create_gemini_client()


def test_creates_client_using_environment_api_key(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return "fake-client"

    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(gemini.genai, "Client", fake_client)

    result = gemini.create_gemini_client()

    assert result == "fake-client"
    assert captured["api_key"] == "test-api-key"


def test_explicit_api_key_overrides_environment(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return "fake-client"

    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    monkeypatch.setattr(gemini.genai, "Client", fake_client)

    gemini.create_gemini_client("explicit-key")

    assert captured["api_key"] == "explicit-key"


def test_api_key_is_stripped(monkeypatch):
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return "fake-client"

    monkeypatch.setenv("GEMINI_API_KEY", "  test-api-key  ")
    monkeypatch.setattr(gemini.genai, "Client", fake_client)

    gemini.create_gemini_client()

    assert captured["api_key"] == "test-api-key"
