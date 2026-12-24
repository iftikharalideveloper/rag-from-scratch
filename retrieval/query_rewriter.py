EXPANSIONS = {
    "programming": [
        "software development",
        "coding",
        "developer tools",
    ],
    "gaming": [
        "gaming performance",
        "graphics",
    ],
}


def rewrite_query(query: str) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    original_query = query.strip()
    rewritten_query = original_query.lower()

    expansion_terms = []

    for keyword, terms in EXPANSIONS.items():
        if keyword in rewritten_query:
            expansion_terms.extend(terms)

    if expansion_terms:
        rewritten_query = (
            f"{rewritten_query} {' '.join(expansion_terms)}"
        )

    return {
        "original_query": original_query,
        "rewritten_query": rewritten_query,
    }