import pytest
from chunk import chunk_text


def test_chunk_text_basic():
    text = "ABCDEFGHIJKL"

    result = chunk_text(text, chunk_size=5, overlap=2)

    expected = ["ABCDE", "DEFGH", "GHIJK", "JKL"]

    assert result == expected


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("Python", chunk_size=0, overlap=0)

def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Python", chunk_size=5, overlap=5)

def test_invalid_text_type():
    with pytest.raises(TypeError):
        chunk_text(12345, chunk_size=5, overlap=2)

def test_empty_text():
    result = chunk_text("", chunk_size=5, overlap=2)

    assert result == []

def test_whitespace_only_text():
    result = chunk_text("     ", chunk_size=5, overlap=2)

    assert result == []


def test_text_shorter_than_chunk_size():
    text = "python"
    result = chunk_text(text, chunk_size=10, overlap=2)
    expected = ["python"]

    assert result == expected

def test_negative_overlap():
    with pytest.raises(ValueError):
        chunk_text("Python", chunk_size=5, overlap=-1)


def test_float_chunk_size():
    with pytest.raises(TypeError):
        chunk_text("Python", chunk_size=5.5, overlap=2)


def test_boolean_chunk_size():
    with pytest.raises(TypeError):
        chunk_text("Python", chunk_size=True, overlap=2)


def test_boolean_overlap():
    with pytest.raises(TypeError):
        chunk_text("Python", chunk_size=5, overlap=True)


def test_zero_overlap():
    result = chunk_text("ABCDEFGHIJ", chunk_size=5, overlap=0)

    expected = ["ABCDE", "FGHIJ"]

    assert result == expected
