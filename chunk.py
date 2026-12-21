
def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int
) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Input text to split.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters shared between chunks.

    Returns:
        A list containing the generated text chunks.

    Raises:
        TypeError: If input types are invalid.
        ValueError: If chunk_size or overlap values are invalid.
    """

    # Input validation
    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if type(chunk_size) is not int:
        raise TypeError("chunk_size must be an integer")

    if type(overlap) is not int:
        raise TypeError("overlap must be an integer")

    # Value validation
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and less than chunk_size"
        )

    # Calculate step size
    step_size = chunk_size - overlap
    chunks = []

    # Generate chunks
    for start in range(0, len(text), step_size):
        end = start + chunk_size
        chunk = text[start:end]

        if not chunk.strip():
            continue

        chunks.append(chunk)

    return chunks


if __name__ == "__main__":
    try:
        result = chunk_text(
            text="ABCDEFGHIJKL",
            chunk_size=5,
            overlap=2
        )

        print(result)

    except (TypeError, ValueError) as error:
        print(f"Invalid Input: {error}")
