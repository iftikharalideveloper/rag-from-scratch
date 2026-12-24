
import pytest
import pymupdf

from ingest import ingest_file


# TXT: Metadata Preservation
def test_ingest_txt_preserves_metadata(tmp_path):
    file_path = tmp_path / "return_policy.txt"

    file_path.write_text(
        "Customers can return products within 30 days.",
        encoding="utf-8"
    )

    result = ingest_file(
        file_path,
        chunk_size=20,
        overlap=5,
        document_id="policy_001",
        document_type="policy"
    )

    assert len(result) > 0

    first_chunk = result[0]

    assert first_chunk["document_id"] == "policy_001"
    assert first_chunk["document_type"] == "policy"
    assert first_chunk["source"] == "return_policy.txt"
    assert first_chunk["chunk_index"] == 0
    assert first_chunk["page"] is None
    assert first_chunk["product_id"] is None
    assert first_chunk["chunk_id"] == "policy_001_chunk_000"


# Unique Chunk IDs and Correct Indexes
def test_ingest_generates_unique_chunk_ids(tmp_path):
    file_path = tmp_path / "shipping_policy.txt"

    file_path.write_text(
        "A" * 100,
        encoding="utf-8"
    )

    result = ingest_file(
        file_path,
        chunk_size=20,
        overlap=5,
        document_id="shipping_001",
        document_type="policy"
    )

    chunk_ids = [chunk["chunk_id"] for chunk in result]
    chunk_indexes = [chunk["chunk_index"] for chunk in result]

    assert len(chunk_ids) == len(set(chunk_ids))
    assert chunk_indexes == list(range(len(result)))


# Product ID Preservation
def test_ingest_preserves_product_id(tmp_path):
    file_path = tmp_path / "laptop.txt"

    file_path.write_text(
        "TechMart laptop with 16GB RAM and 512GB SSD.",
        encoding="utf-8"
    )

    result = ingest_file(
        file_path,
        chunk_size=100,
        overlap=10,
        document_id="product_001",
        document_type="product",
        product_id="LAP-001"
    )

    assert len(result) == 1
    assert result[0]["product_id"] == "LAP-001"
    assert result[0]["document_type"] == "product"


# PDF Page Number Preservation
def test_ingest_preserves_pdf_page_numbers(tmp_path):
    file_path = tmp_path / "shipping_guide.pdf"

    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text(
            (72, 72),
            "Shipping information for customers."
        )

        page2 = pdf.new_page()
        page2.insert_text(
            (72, 72),
            "Delivery information and tracking."
        )

        pdf.save(file_path)

    result = ingest_file(
        file_path,
        chunk_size=200,
        overlap=20,
        document_id="guide_001",
        document_type="guide"
    )

    pages = [chunk["page"] for chunk in result]

    assert pages == [1, 2]
    assert all(
        chunk["document_id"] == "guide_001"
        for chunk in result
    )


# PDF: Global Chunk Index and Unique IDs Across Pages
def test_ingest_generates_unique_chunk_ids_across_pdf_pages(tmp_path):
    file_path = tmp_path / "multi_page_guide.pdf"

    with pymupdf.open() as pdf:
        page1 = pdf.new_page()
        page1.insert_text(
            (72, 72),
            "A" * 60
        )

        page2 = pdf.new_page()
        page2.insert_text(
            (72, 72),
            "B" * 60
        )

        pdf.save(file_path)

    result = ingest_file(
        file_path,
        chunk_size=20,
        overlap=0,
        document_id="guide_002",
        document_type="guide"
    )

    chunk_ids = [chunk["chunk_id"] for chunk in result]
    chunk_indexes = [chunk["chunk_index"] for chunk in result]
    pages = [chunk["page"] for chunk in result]

    assert len(result) == 6
    assert len(chunk_ids) == len(set(chunk_ids))

    assert chunk_indexes == list(range(6))

    assert pages == [1, 1, 1, 2, 2, 2]

    assert chunk_ids == [
        f"guide_002_chunk_{index:03d}"
        for index in range(6)
    ]


# Unsupported File Format
def test_ingest_rejects_unsupported_file_format(tmp_path):
    file_path = tmp_path / "document.docx"

    file_path.write_text(
        "Sample content",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported file format: .docx"
    ):
        ingest_file(
            file_path,
            chunk_size=100,
            overlap=10,
            document_id="doc_001",
            document_type="guide"
        )


# Empty File
def test_ingest_returns_empty_list_for_empty_file(tmp_path):
    file_path = tmp_path / "empty_policy.txt"

    file_path.write_text("", encoding="utf-8")

    result = ingest_file(
        file_path,
        chunk_size=100,
        overlap=10,
        document_id="policy_002",
        document_type="policy"
    )

    assert result == []
