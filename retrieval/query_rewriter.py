
import re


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
    "process": [
        "processing",
        "order processing",
        "order preparation",
    ],
    "processing": [
        "process",
        "order processing",
        "order preparation",
    ],
    "confirmed order": [
        "order confirmation",
        "after confirmation",
        "business day",
    ],
}


def rewrite_query(query: str) -> dict:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")

    original_query = query.strip()
    normalized_query = original_query.lower()

    expansion_terms = []
    seen_terms = set()

    for keyword, terms in EXPANSIONS.items():
        pattern = rf"\b{re.escape(keyword)}\b"

        if re.search(pattern, normalized_query):
            for term in terms:
                normalized_term = term.lower()

                if re.search(
                    rf"\b{re.escape(normalized_term)}\b",
                    normalized_query,
                ):
                    continue

                if normalized_term not in seen_terms:
                    expansion_terms.append(normalized_term)
                    seen_terms.add(normalized_term)

    rewritten_query = normalized_query

    if expansion_terms:
        rewritten_query = (
            f"{rewritten_query} {' '.join(expansion_terms)}"
        )

    return {
        "original_query": original_query,
        "rewritten_query": rewritten_query,
    }
