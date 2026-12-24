def filter_documents(
    documents: list[dict],
    filters: dict,
) -> list[dict]:

    if not isinstance(documents, list):
        raise ValueError("documents must be a list")

    if not isinstance(filters, dict):
        raise ValueError("filters must be a dictionary")

    if not filters:
        return documents.copy()

    results = []

    for document in documents:

        if not isinstance(document, dict):
            raise ValueError("Every document must be a dictionary")

        matches = True

        for field, condition in filters.items():

            if field not in document:
                matches = False
                break

            value = document[field]

            if isinstance(condition, dict):

                if not condition:
                    raise ValueError("Filter condition cannot be empty")

                for operator, expected in condition.items():

                    if operator not in ("gte", "lte"):
                        raise ValueError(f"Unsupported operator: {operator}")

                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or isinstance(expected, bool)
                        or not isinstance(expected, (int, float))
                    ):
                        matches = False
                        break

                    if operator == "gte" and value < expected:
                        matches = False
                        break

                    if operator == "lte" and value > expected:
                        matches = False
                        break

                if not matches:
                    break

            elif value != condition:
                matches = False
                break

        if matches:
            results.append(document)

    return results