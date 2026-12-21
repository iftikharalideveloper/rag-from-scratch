
import pytest
import pymupdf

from load import load_txt, load_md, load_pdf


# =========================
# TXT LOADER TESTS
# =========================

def test_load_txt_successfully(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8"
    )

    result = load_txt(file_path)

    assert len(result) == 1
    assert result[0]["text"] == "Python is a programming language."
    assert result[0]["source"] == "sample.txt"


def test_load_txt_returns_list_of_dictionaries(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello Python", encoding="utf-8")

    result = load_txt(file_path)

    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert "text" in result[0]
    assert "source" in result[0]


def test_load_txt_preserves_unicode(tmp_path):
    file_path = tmp_path / "urdu.txt"
    file_path.write_text(
        "Python programming is interesting. سلام",
        encoding="utf-8"
    )

    result = load_txt(file_path)

    assert "سلام" in result[0]["text"]


def test_load_txt_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = load_txt(file_path)

    assert len(result) == 1
    assert result[0]["text"] == ""
    assert result[0]["source"] == "empty.txt"


def test_load_txt_rejects_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_text("Sample content", encoding="utf-8")

    with pytest.raises(ValueError):
        load_txt(file_path)


def test_load_txt_accepts_uppercase_extension(tmp_path):
    file_path = tmp_path / "sample.TXT"
    file_path.write_text("Python RAG project", encoding="utf-8")

    result = load_txt(file_path)

    assert result[0]["text"] == "Python RAG project"
    assert result[0]["source"] == "sample.TXT"


def test_load_txt_missing_file():
    with pytest.raises(FileNotFoundError):
        load_txt("missing_file.txt")


def test_load_txt_accepts_path_object(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello RAG", encoding="utf-8")

    result = load_txt(file_path)

    assert result[0]["text"] == "Hello RAG"
    assert result[0]["source"] == "sample.txt"


# =========================
# MARKDOWN LOADER TESTS
# =========================

def test_load_md_successfully(tmp_path):
    file_path = tmp_path / "sample.md"
    content = "# Python\nPython is a programming language."

    file_path.write_text(content, encoding="utf-8")

    result = load_md(file_path)

    assert len(result) == 1
    assert result[0]["text"] == content
    assert result[0]["source"] == "sample.md"


def test_load_md_returns_list_of_dictionaries(tmp_path):
    file_path = tmp_path / "sample.md"
    file_path.write_text("Hello Markdown", encoding="utf-8")

    result = load_md(file_path)

    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert "text" in result[0]
    assert "source" in result[0]


def test_load_md_preserves_formatting(tmp_path):
    content = "# Heading\n\n- Item 1\n- Item 2"

    file_path = tmp_path / "format.md"
    file_path.write_text(content, encoding="utf-8")

    result = load_md(file_path)

    assert result[0]["text"] == content


def test_load_md_preserves_unicode(tmp_path):
    file_path = tmp_path / "urdu.md"
    file_path.write_text(
        "Python programming سلام",
        encoding="utf-8"
    )

    result = load_md(file_path)

    assert "سلام" in result[0]["text"]


def test_load_md_empty_file(tmp_path):
    file_path = tmp_path / "empty.md"
    file_path.write_text("", encoding="utf-8")

    result = load_md(file_path)

    assert len(result) == 1
    assert result[0]["text"] == ""
    assert result[0]["source"] == "empty.md"


def test_load_md_rejects_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello", encoding="utf-8")

    with pytest.raises(ValueError):
        load_md(file_path)


def test_load_md_accepts_uppercase_extension(tmp_path):
    file_path = tmp_path / "sample.MD"
    file_path.write_text("# Python", encoding="utf-8")

    result = load_md(file_path)

    assert result[0]["text"] == "# Python"
    assert result[0]["source"] == "sample.MD"


def test_load_md_accepts_markdown_extension(tmp_path):
    file_path = tmp_path / "guide.markdown"
    file_path.write_text("# Guide", encoding="utf-8")

    result = load_md(file_path)

    assert result[0]["text"] == "# Guide"
    assert result[0]["source"] == "guide.markdown"


def test_load_md_missing_file():
    with pytest.raises(FileNotFoundError):
        load_md("missing_file.md")


# =========================
# PDF LOADER TESTS
# =========================

def test_load_pdf_successfully(tmp_path):
    file_path = tmp_path / "sample.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Python is a programming language.")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert len(result) == 1
    assert result[0]["text"].strip() == "Python is a programming language."
    assert result[0]["source"] == "sample.pdf"
    assert result[0]["page"] == 1


def test_load_pdf_extracts_multiple_pages(tmp_path):
    file_path = tmp_path / "multiple_pages.pdf"

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text((72, 72), "First page content")

    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Second page content")

    page3 = pdf.new_page()
    page3.insert_text((72, 72), "Third page content")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert len(result) == 3
    assert result[0]["page"] == 1
    assert result[1]["page"] == 2
    assert result[2]["page"] == 3

    assert "First page content" in result[0]["text"]
    assert "Second page content" in result[1]["text"]
    assert "Third page content" in result[2]["text"]


def test_load_pdf_skips_empty_pages(tmp_path):
    file_path = tmp_path / "empty_page.pdf"

    pdf = pymupdf.open()

    page1 = pdf.new_page()
    page1.insert_text((72, 72), "First page content")

    pdf.new_page()

    page3 = pdf.new_page()
    page3.insert_text((72, 72), "Third page content")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert len(result) == 2
    assert result[0]["page"] == 1
    assert result[1]["page"] == 3

    assert "First page content" in result[0]["text"]
    assert "Third page content" in result[1]["text"]


def test_load_pdf_rejects_unsupported_extension(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("This is not a PDF", encoding="utf-8")

    with pytest.raises(ValueError):
        load_pdf(file_path)


def test_load_pdf_accepts_uppercase_extension(tmp_path):
    file_path = tmp_path / "sample.PDF"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Python RAG project")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert result[0]["text"].strip() == "Python RAG project"
    assert result[0]["source"] == "sample.PDF"
    assert result[0]["page"] == 1


def test_load_pdf_missing_file():
    with pytest.raises(pymupdf.FileNotFoundError):
        load_pdf("missing_file.pdf")


def test_load_pdf_accepts_path_object(tmp_path):
    file_path = tmp_path / "sample.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Hello RAG")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert result[0]["text"].strip() == "Hello RAG"
    assert result[0]["source"] == "sample.pdf"
    assert result[0]["page"] == 1


def test_load_pdf_returns_list_of_dictionaries(tmp_path):
    file_path = tmp_path / "sample.pdf"

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Python programming")

    pdf.save(file_path)
    pdf.close()

    result = load_pdf(file_path)

    assert isinstance(result, list)
    assert isinstance(result[0], dict)
    assert "text" in result[0]
    assert "source" in result[0]
    assert "page" in result[0]
