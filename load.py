
from pathlib import Path

import pymupdf


def load_txt(file_path: str | Path) -> list[dict[str, str]]:
    """
    Load a TXT file and return its text with source metadata.

    Args:
        file_path: Path to the TXT file.

    Returns:
        A list containing a dictionary with extracted text
        and source filename.
    """

    path = Path(file_path)

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    document = {
        "text": content,
        "source": path.name
    }

    return [document]


def load_md(file_path: str | Path) -> list[dict[str, str]]:
    """
    Load a Markdown file and return its text with source metadata.

    Args:
        file_path: Path to the Markdown file.

    Returns:
        A list containing a dictionary with extracted text
        and source filename.
    """

    path = Path(file_path)

    if path.suffix.lower() not in {".md", ".markdown"}:
        raise ValueError("Only Markdown files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    document = {
        "text": content,
        "source": path.name
    }

    return [document]


def load_pdf(file_path: str | Path) -> list[dict[str, str | int]]:
    """
    Load a PDF and extract text from each non-empty page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of dictionaries containing page text,
        source filename, and page number.
    """

    path = Path(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    documents = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text()

            if not content.strip():
                continue

            document = {
                "text": content,
                "source": path.name,
                "page": page_number
            }

            documents.append(document)

    return documents
