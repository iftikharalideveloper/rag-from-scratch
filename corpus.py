
from pathlib import Path

from ingest import ingest_file
from load import load_products
from products import products_to_documents


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"

POLICIES_DIR = DATA_DIR / "policies"
GUIDES_DIR = DATA_DIR / "guides"
DOCUMENTS_DIR = DATA_DIR / "documents"
PRODUCTS_FILE = DATA_DIR / "samples" / "products.json"

# Source Markdown is retained for PDF generation,
# but its scanned PDF version is used in the corpus.
SCANNED_MANUAL_SOURCE = GUIDES_DIR / "device_care_manual.md"

CUSTOMER_GUIDE_PDF = (
    DOCUMENTS_DIR / "techmart_customer_guide.pdf"
)

SCANNED_MANUAL_PDF = (
    DOCUMENTS_DIR / "techmart_device_care_manual.pdf"
)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def ingest_markdown_files(
    directory: Path,
    document_type: str,
) -> list[dict]:
    documents = []

    for file_path in sorted(directory.glob("*.md")):

        # Avoid ingesting the same content twice.
        if file_path == SCANNED_MANUAL_SOURCE:
            continue

        file_documents = ingest_file(
            file_path,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
            document_id=file_path.stem,
            document_type=document_type,
        )

        documents.extend(file_documents)

    return documents


def load_corpus() -> list[dict]:
    """
    Load and ingest the complete TechMart knowledge base.

    Includes policies, Markdown guides, digital PDFs,
    scanned PDFs with OCR, and structured product documents.
    """

    required_paths = [
        POLICIES_DIR,
        GUIDES_DIR,
        DOCUMENTS_DIR,
        PRODUCTS_FILE,
        CUSTOMER_GUIDE_PDF,
        SCANNED_MANUAL_SOURCE,
        SCANNED_MANUAL_PDF,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found: {path}"
            )

    # 1. Policies
    policy_documents = ingest_markdown_files(
        POLICIES_DIR,
        document_type="policy",
    )

    # 2. Markdown guides (excluding scanned manual source)
    guide_documents = ingest_markdown_files(
        GUIDES_DIR,
        document_type="guide",
    )

    # 3. Existing digital customer guide
    pdf_documents = ingest_file(
        CUSTOMER_GUIDE_PDF,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        document_id="techmart_customer_guide",
        document_type="guide",
    )

    # 4. New scanned customer manual (OCR fallback)
    scanned_manual_documents = ingest_file(
        SCANNED_MANUAL_PDF,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP,
        document_id="techmart_device_care_manual",
        document_type="guide",
    )

    # 5. Structured products
    products = load_products(PRODUCTS_FILE)
    product_documents = products_to_documents(products)

    for document in product_documents:
        document["chunk_id"] = (
            f"product_{document['product_id']}"
        )
        document["document_type"] = "product"

    # Combine all corpus documents
    all_documents = (
        policy_documents
        + guide_documents
        + pdf_documents
        + scanned_manual_documents
        + product_documents
    )

    # Validate unique chunk IDs
    chunk_ids = [
        document["chunk_id"]
        for document in all_documents
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found in TechMart corpus"
        )

    return all_documents
