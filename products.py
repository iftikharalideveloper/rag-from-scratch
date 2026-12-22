def product_to_text(product: dict) -> dict:
    """
    Convert a structured product into embedding-friendly text
    while preserving its metadata.
    """

    description = product["description"].strip().rstrip(".")

    lines = [
        f"Product: {product['name']}.",
        f"Product ID: {product['product_id']}.",
        f"Category: {product['category']}.",
        f"Brand: {product['brand']}.",
        f"Description: {description}.",
    ]

    # Convert specifications into readable text
    for key, value in product["specifications"].items():
        lines.append(f"{key.upper()}: {value}.")

    # Build embedding-friendly text
    text = "\n".join(lines)

    # Preserve product metadata
    return {
        "text": text,
        "product_id": product["product_id"],
        "category": product["category"],
        "brand": product["brand"],
        "source": "products.json",
    }


def products_to_documents(products: list[dict]) -> list[dict]:
    """
    Convert multiple structured products into embedding documents.
    """

    documents = []

    for product in products:
        document = product_to_text(product)
        documents.append(document)

    return documents
