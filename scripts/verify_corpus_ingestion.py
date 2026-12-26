
from collections import Counter
from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from corpus import load_corpus


# None = display all chunks.
# A filename = display only that source's chunks.
SOURCE_FILTER = "techmart_device_care_manual.pdf"


def main() -> None:
    all_documents = load_corpus()

    policy_documents = [
        document
        for document in all_documents
        if document["document_type"] == "policy"
    ]

    guide_documents = [
        document
        for document in all_documents
        if (
            document["document_type"] == "guide"
            and document["source"] != "techmart_customer_guide.pdf"
        )
    ]

    pdf_documents = [
        document
        for document in all_documents
        if document["source"] == "techmart_customer_guide.pdf"
    ]

    product_documents = [
        document
        for document in all_documents
        if document["document_type"] == "product"
    ]

    # Corpus summary
    print("\n========== CORPUS SUMMARY ==========")
    print(f"Policy chunks: {len(policy_documents)}")
    print(f"Buying guide chunks: {len(guide_documents)}")
    print(f"PDF chunks: {len(pdf_documents)}")
    print(f"Product documents: {len(product_documents)}")
    print(f"Total documents: {len(all_documents)}")

    # Unique chunk ID verification
    chunk_ids = [
        document["chunk_id"]
        for document in all_documents
    ]

    unique_ids = set(chunk_ids)

    print("\n========== ID VALIDATION ==========")
    print(f"Total chunk IDs: {len(chunk_ids)}")
    print(f"Unique chunk IDs: {len(unique_ids)}")

    if len(chunk_ids) != len(unique_ids):
        raise ValueError("Duplicate chunk IDs detected")

    print("Chunk IDs: VALID")

    # Source counts
    source_counts = Counter(
        document["source"]
        for document in all_documents
    )

    print("\n========== SOURCE COUNTS ==========")

    for source, count in sorted(source_counts.items()):
        print(f"{source}: {count}")

    # Document type counts
    type_counts = Counter(
        document["document_type"]
        for document in all_documents
    )

    print("\n========== DOCUMENT TYPES ==========")

    for document_type, count in sorted(type_counts.items()):
        print(f"{document_type}: {count}")

    # PDF page coverage
    pdf_pages = sorted({
        document["page"]
        for document in pdf_documents
        if document.get("page") is not None
    })

    print("\n========== PDF PAGE COVERAGE ==========")
    print(f"Pages: {pdf_pages}")
    print(f"Total pages represented: {len(pdf_pages)}")

    # Optional source filter
    if SOURCE_FILTER is None:
        display_documents = all_documents
    else:
        display_documents = [
            document
            for document in all_documents
            if document["source"] == SOURCE_FILTER
        ]

        if not display_documents:
            raise ValueError(
                f"No chunks found for source: {SOURCE_FILTER}"
            )

    # Chunk manifest
    print("\n========== CHUNK ID MANIFEST ==========")
    print(f"Source filter: {SOURCE_FILTER}")
    print(f"Displayed chunks: {len(display_documents)}")

    for document in display_documents:
        print(f"\nID: {document['chunk_id']}")
        print(f"SOURCE: {document['source']}")
        print(f"TYPE: {document['document_type']}")
        print(f"TEXT:\n{document['text']}")


if __name__ == "__main__":
    main()
