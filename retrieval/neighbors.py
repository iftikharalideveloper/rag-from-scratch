
def build_corpus_lookup(
    documents: list[dict],
) -> tuple[dict, dict]:

    if not isinstance(documents, list):
        raise ValueError("documents must be a list")

    corpus_by_id = {}
    grouped = {}

    for document in documents:

        if not isinstance(document, dict):
            raise ValueError("Every document must be a dictionary")

        chunk_id = document.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Every document must have a valid chunk_id")

        if chunk_id in corpus_by_id:
            raise ValueError(f"Duplicate chunk_id: {chunk_id}")

        corpus_by_id[chunk_id] = document

        document_id = document.get("document_id")
        chunk_index = document.get("chunk_index")

        # Documents without complete chunk metadata are standalone.
        if document_id is None or chunk_index is None:
            continue

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"Invalid document_id for {chunk_id}")

        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            raise ValueError(f"Invalid chunk_index for {chunk_id}")

        grouped.setdefault(document_id, {})

        if chunk_index in grouped[document_id]:
            raise ValueError(
                f"Duplicate chunk_index {chunk_index} "
                f"inside document {document_id}"
            )

        grouped[document_id][chunk_index] = document

    return corpus_by_id, grouped


def add_neighbor_context(
    documents: list[dict],
    corpus_by_id: dict,
    grouped: dict,
) -> list[dict]:

    if not isinstance(documents, list):
        raise ValueError("documents must be a list")

    expanded = []

    for candidate in documents:

        if not isinstance(candidate, dict):
            raise ValueError("Every candidate must be a dictionary")

        chunk_id = candidate.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Every candidate must have a valid chunk_id")

        if chunk_id not in corpus_by_id:
            raise ValueError(f"Retrieved chunk not found: {chunk_id}")

        original = corpus_by_id[chunk_id]

        document_id = original.get("document_id")
        chunk_index = original.get("chunk_index")

        # Standalone documents do not have neighboring chunks.
        if (
            document_id is None
            or chunk_index is None
            or document_id not in grouped
        ):
            context_chunks = [original]

        else:
            document_chunks = grouped[document_id]

            previous = document_chunks.get(chunk_index - 1)
            following = document_chunks.get(chunk_index + 1)

            context_chunks = []

            if previous is not None:
                context_chunks.append(previous)

            context_chunks.append(original)

            if following is not None:
                context_chunks.append(following)

        # Remove duplicate chunks while preserving their order.
        unique_context = {}

        for chunk in context_chunks:
            unique_context.setdefault(chunk["chunk_id"], chunk)

        context_chunks = list(unique_context.values())

        expanded.append(
            {
                **candidate,
                "text": "\n\n".join(
                    chunk["text"] for chunk in context_chunks
                ),
                "context_chunks": [
                    {
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                        "source": chunk.get("source"),
                        "document_id": chunk.get("document_id"),
                        "chunk_index": chunk.get("chunk_index"),
                        "page": chunk.get("page"),
                    }
                    for chunk in context_chunks
                ],
            }
        )

    return expanded


def expand_context_documents(
    candidates: list[dict],
) -> list[dict]:

    if not isinstance(candidates, list):
        raise ValueError("candidates must be a list")

    unique_chunks = {}

    for candidate in candidates:

        if not isinstance(candidate, dict):
            raise ValueError("Every candidate must be a dictionary")

        context_chunks = candidate.get("context_chunks")

        if not isinstance(context_chunks, list):
            raise ValueError("Candidate is missing context_chunks")

        for chunk in context_chunks:

            if not isinstance(chunk, dict):
                raise ValueError("Every context chunk must be a dictionary")

            chunk_id = chunk.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError("Every context chunk must have a valid chunk_id")

            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError(f"Invalid text for context chunk: {chunk_id}")

            # Keep the first occurrence and preserve retrieval order.
            unique_chunks.setdefault(chunk_id, chunk)

    return list(unique_chunks.values())
