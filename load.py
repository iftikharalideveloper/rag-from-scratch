from pathlib import Path
import json

import pymupdf


# TXT Loader
def load_txt(file_path: str | Path) -> list[dict[str, str]]:
    path = Path(file_path)

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    document = {"text": content, "source": path.name}

    return [document]


# Markdown Loader
def load_md(file_path: str | Path) -> list[dict[str, str]]:
    path = Path(file_path)

    if path.suffix.lower() not in {".md", ".markdown"}:
        raise ValueError("Only Markdown files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    document = {"text": content, "source": path.name}

    return [document]


# PDF Loader
def load_pdf(file_path: str | Path) -> list[dict[str, str | int]]:
    path = Path(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    documents = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text()

            if not content.strip():
                continue

            document = {"text": content, "source": path.name, "page": page_number}

            documents.append(document)

    return documents


# JSON Product Loader
def load_products(file_path: str | Path) -> list[dict]:
    path = Path(file_path)

    if path.suffix.lower() != ".json":
        raise ValueError("Only JSON files are supported")

    with path.open("r", encoding="utf-8") as file:
        products = json.load(file)

    if not isinstance(products, list):
        raise ValueError("Product JSON must contain a list")

    required_fields = {
        "product_id",
        "name",
        "category",
        "brand",
        "price_pkr",
        "stock",
        "description",
        "specifications",
    }

    for index, product in enumerate(products):

        if not isinstance(product, dict):
            raise ValueError(f"Product at index {index} must be an object")

        missing_fields = required_fields - product.keys()

        if missing_fields:
            raise ValueError(
                f"Product at index {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

    return products
