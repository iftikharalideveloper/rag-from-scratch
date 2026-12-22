
import json
import pytest

from load import load_products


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
            "specifications": {
                "ram": "16GB",
                "storage": "512GB SSD"
            }
        }
    ]

    file_path.write_text(
        json.dumps(products),
        encoding="utf-8"
    )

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
                "storage": "512GB SSD"
            }
        }
    ]

    file_path.write_text(
        json.dumps(products),
        encoding="utf-8"
    )

    result = load_products(file_path)

    assert result[0]["specifications"]["ram"] == "16GB"
    assert result[0]["specifications"]["storage"] == "512GB SSD"


# Empty Product List
def test_load_products_returns_empty_list(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text("[]", encoding="utf-8")

    result = load_products(file_path)

    assert result == []


# Invalid JSON Syntax
def test_load_products_rejects_invalid_json(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text(
        '{"product_id": "LAP-001"',
        encoding="utf-8"
    )

    with pytest.raises(json.JSONDecodeError):
        load_products(file_path)


# JSON Must Contain a List
def test_load_products_rejects_non_list_data(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text(
        '{"product_id": "LAP-001"}',
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Product JSON must contain a list"
    ):
        load_products(file_path)


# Each Product Must Be an Object
def test_load_products_rejects_non_object_product(tmp_path):
    file_path = tmp_path / "products.json"

    file_path.write_text(
        '["LAP-001"]',
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Product at index 0 must be an object"
    ):
        load_products(file_path)


# Required Fields Validation
def test_load_products_rejects_missing_fields(tmp_path):
    file_path = tmp_path / "products.json"

    products = [
        {
            "product_id": "LAP-001",
            "name": "TechMart Laptop"
        }
    ]

    file_path.write_text(
        json.dumps(products),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="is missing fields"
    ):
        load_products(file_path)


# Unsupported File Format
def test_load_products_rejects_unsupported_format(tmp_path):
    file_path = tmp_path / "products.txt"

    file_path.write_text(
        "Sample content",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Only JSON files are supported"
    ):
        load_products(file_path)
