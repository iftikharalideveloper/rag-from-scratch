
from pathlib import Path

from chunk import chunk_text
from load import load_txt, load_md, load_pdf


def ingest_file(
    file_path: str | Path,
    chunk_size: int,
    overlap: int,
    *,
    document_id: str,
    document_type: str,
    product_id: str | None = None,
) -> list[dict]:

    path = Path(file_path)
    extension = path.suffix.lower()

    # Select the appropriate loader
    if extension == ".txt":
        documents = load_txt(path)

    elif extension in {".md", ".markdown"}:
        documents = load_md(path)

    elif extension == ".pdf":
        documents = load_pdf(path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    # Generate chunks and preserve metadata
    all_chunks = []

    for document in documents:

        text = document["text"]

        chunks = chunk_text(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk in chunks:

            # Global index across the entire document
            chunk_index = len(all_chunks)

            chunk_record = {
                "chunk_id": f"{document_id}_chunk_{chunk_index:03d}",
                "document_id": document_id,
                "document_type": document_type,
                "text": chunk,
                "source": document["source"],
                "chunk_index": chunk_index,
                "page": document.get("page"),
                "product_id": product_id,
            }

            all_chunks.append(chunk_record)

    return all_chunks
