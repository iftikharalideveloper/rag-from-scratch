from pathlib import Path
import json
import math

import pymupdf


# TXT Loader
def load_txt(file_path: str | Path) -> list[dict[str, str]]:
    path = Path(file_path)

    if path.suffix.lower() != ".txt":
        raise ValueError("Only TXT files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    return [{"text": content, "source": path.name}]


# Markdown Loader
def load_md(file_path: str | Path) -> list[dict[str, str]]:
    path = Path(file_path)

    if path.suffix.lower() not in {".md", ".markdown"}:
        raise ValueError("Only Markdown files are supported")

    with path.open("r", encoding="utf-8") as file:
        content = file.read()

    return [{"text": content, "source": path.name}]


# PDF Loader


# PDF Loader
def load_pdf(file_path: str | Path) -> list[dict[str, str | int]]:
    path = Path(file_path)

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    documents = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            # Step 1: Try normal text extraction first
            content = page.get_text()

            # Step 2: Use OCR only if normal extraction is empty
            if not content.strip():
                ocr_textpage = page.get_textpage_ocr(language="eng", dpi=300, full=True)

                content = page.get_text(textpage=ocr_textpage)

            # Step 3: Skip pages where even OCR finds no text
            if not content.strip():
                continue

            # Step 4: Preserve existing metadata
            documents.append(
                {"text": content, "source": path.name, "page": page_number}
            )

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

    seen_product_ids = set()

    for index, product in enumerate(products):

        # Product must be an object
        if not isinstance(product, dict):
            raise ValueError(f"Product at index {index} must be an object")

        # Required fields
        missing_fields = required_fields - product.keys()

        if missing_fields:
            raise ValueError(
                f"Product at index {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        # Required text fields
        text_fields = ["product_id", "name", "category", "brand", "description"]

        for field in text_fields:
            value = product[field]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Product at index {index}: " f"{field} must be a non-empty string"
                )

        # Unique Product ID
        product_id = product["product_id"].strip()

        if product_id in seen_product_ids:
            raise ValueError(f"Duplicate product_id: {product_id}")

        seen_product_ids.add(product_id)

        # Price validation
        price = product["price_pkr"]

        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(price)
            or price < 0
        ):
            raise ValueError(
                f"Product at index {index}: " "price_pkr must be a non-negative number"
            )

        # Stock validation
        stock = product["stock"]

        if isinstance(stock, bool) or not isinstance(stock, int) or stock < 0:
            raise ValueError(
                f"Product at index {index}: " "stock must be a non-negative integer"
            )

        # Specifications validation
        if not isinstance(product["specifications"], dict):
            raise ValueError(
                f"Product at index {index}: " "specifications must be a dictionary"
            )

    return products
