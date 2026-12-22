import json
import pytest

from load import load_products
from products import product_to_text, products_to_documents


# Valid Product JSON
def test_load_products_returns_product_records(tmp_path):
    file_path = tmp_path / "products.json"

    products = [
        {
            "product_id": "LAP-001",
            "name": "TechMart ProBook 15",
            "category": "Laptop",
            "brand": "TechMart",
            "price_pkr": 150000,
            "stock": 10,
            "description": "Professional laptop.",
            "specifications": {"ram": "16GB", "storage": "512GB SSD"},
        }
    ]

    file_path.write_text(json.dumps(products), encoding="utf-8")

    result = load_products(file_path)

    assert result == products
    assert result[0]["product_id"] == "LAP-001"


# Nested Specifications Preservation
def test_load_products_preserves_specifications(tmp_path):
    file_path = tmp_path / "products.json"

    products = [
        {
            "product_id": "LAP-001",
            "name": "TechMart ProBook 15",
            "category": "Laptop",
            "brand": "TechMart",
            "price_pkr": 150000,
            "stock": 10,
            "description": "Professional laptop.",
            "specifications": {
                "processor": "Intel Core i5",
                "ram": "16GB",
                "storage": "512GB SSD",
            },
        }
    ]

    file_path.write_text(json.dumps(products), encoding="utf-8")

    result = load_products(file_path)

    assert result[0]["specifications"]["ram"] == "16GB"
    assert result[0]["specifications"]["storage"] == "512GB SSD"


# Empty Product List
def test_load_products_returns_empty_list(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text("[]", encoding="utf-8")

    assert load_products(file_path) == []


# Invalid JSON Syntax
def test_load_products_rejects_invalid_json(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text('{"product_id": "LAP-001"', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_products(file_path)


# JSON Must Contain a List
def test_load_products_rejects_non_list_data(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text('{"product_id": "LAP-001"}', encoding="utf-8")

    with pytest.raises(ValueError, match="Product JSON must contain a list"):
        load_products(file_path)


# Each Product Must Be an Object
def test_load_products_rejects_non_object_product(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text('["LAP-001"]', encoding="utf-8")

    with pytest.raises(ValueError, match="must be an object"):
        load_products(file_path)


# Required Fields Validation
def test_load_products_rejects_missing_fields(tmp_path):
    file_path = tmp_path / "products.json"

    products = [{"product_id": "LAP-001", "name": "TechMart Laptop"}]

    file_path.write_text(json.dumps(products), encoding="utf-8")

    with pytest.raises(ValueError, match="is missing fields"):
        load_products(file_path)


# Unsupported File Format
def test_load_products_rejects_unsupported_format(tmp_path):
    file_path = tmp_path / "products.txt"

    file_path.write_text("Sample content", encoding="utf-8")

    with pytest.raises(ValueError, match="Only JSON files are supported"):
        load_products(file_path)


# Helper: Create a Valid Product
def make_product(**overrides):
    product = {
        "product_id": "LAP-001",
        "name": "TechMart ProBook 15",
        "category": "Laptop",
        "brand": "TechMart",
        "price_pkr": 150000,
        "stock": 10,
        "description": "Professional laptop.",
        "specifications": {"ram": "16GB", "storage": "512GB SSD"},
    }

    product.update(overrides)
    return product


# Helper: Write Products to JSON
def write_products(tmp_path, products):
    file_path = tmp_path / "products.json"
    file_path.write_text(json.dumps(products), encoding="utf-8")
    return file_path


# Empty Required Text Fields
@pytest.mark.parametrize(
    "field", ["product_id", "name", "category", "brand", "description"]
)
def test_load_products_rejects_empty_text_fields(tmp_path, field):
    product = make_product(**{field: "   "})
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-empty string"):
        load_products(file_path)


# Required Text Fields Must Be Strings
@pytest.mark.parametrize(
    "field", ["product_id", "name", "category", "brand", "description"]
)
def test_load_products_rejects_non_string_text_fields(tmp_path, field):
    product = make_product(**{field: 123})
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-empty string"):
        load_products(file_path)


# Duplicate Product IDs
def test_load_products_rejects_duplicate_product_ids(tmp_path):
    products = [make_product(), make_product(name="Another Laptop")]

    file_path = write_products(tmp_path, products)

    with pytest.raises(ValueError, match="Duplicate product_id"):
        load_products(file_path)


# Negative Price
def test_load_products_rejects_negative_price(tmp_path):
    product = make_product(price_pkr=-100)
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-negative number"):
        load_products(file_path)


# Invalid Price Types
@pytest.mark.parametrize("price", ["150000", True, None])
def test_load_products_rejects_invalid_price_types(tmp_path, price):
    product = make_product(price_pkr=price)
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-negative number"):
        load_products(file_path)


# Negative Stock
def test_load_products_rejects_negative_stock(tmp_path):
    product = make_product(stock=-5)
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-negative integer"):
        load_products(file_path)


# Invalid Stock Types
@pytest.mark.parametrize("stock", [1.5, "10", True, None])
def test_load_products_rejects_invalid_stock_types(tmp_path, stock):
    product = make_product(stock=stock)
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="non-negative integer"):
        load_products(file_path)


# Specifications Must Be a Dictionary
@pytest.mark.parametrize("specifications", ["16GB RAM", [], None])
def test_load_products_rejects_invalid_specifications(tmp_path, specifications):
    product = make_product(specifications=specifications)
    file_path = write_products(tmp_path, [product])

    with pytest.raises(ValueError, match="specifications must be a dictionary"):
        load_products(file_path)


# Product to Embedding-Friendly Text


# Product to Text with Metadata Preservation
def test_product_to_text():
    product = {
        "product_id": "LAP-001",
        "name": "TechMart ProBook 15",
        "category": "Laptop",
        "brand": "TechMart",
        "price_pkr": 150000,
        "stock": 10,
        "description": "Professional laptop.",
        "specifications": {
            "processor": "Intel Core i5",
            "ram": "16GB",
            "storage": "512GB SSD",
        },
    }

    result = product_to_text(product)

    # Text validation
    assert "Product: TechMart ProBook 15." in result["text"]
    assert "Product ID: LAP-001." in result["text"]
    assert "RAM: 16GB." in result["text"]
    assert "STORAGE: 512GB SSD." in result["text"]
    assert "Description: Professional laptop." in result["text"]

    # Metadata validation
    assert result["product_id"] == "LAP-001"
    assert result["category"] == "Laptop"
    assert result["brand"] == "TechMart"
    assert result["source"] == "products.json"


# Multiple Products to Documents
def test_products_to_documents():
    products = [
        make_product(product_id="LAP-001", name="TechMart ProBook 15"),
        make_product(product_id="LAP-002", name="TechMart UltraBook 14"),
        make_product(product_id="PHONE-001", name="TechMart Smart X"),
    ]

    result = products_to_documents(products)

    assert len(result) == 3

    assert result[0]["product_id"] == "LAP-001"
    assert result[1]["product_id"] == "LAP-002"
    assert result[2]["product_id"] == "PHONE-001"

    assert "TechMart ProBook 15" in result[0]["text"]
    assert "TechMart UltraBook 14" in result[1]["text"]
    assert "TechMart Smart X" in result[2]["text"]
