from sentence_transformers import SentenceTransformer


class LocalEmbeddingModel:
    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
    ):
        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            device="cpu",
        )

        self.dimension = self.model.get_embedding_dimension()

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("All documents must be non-empty strings")

        prefixed_texts = [f"passage: {text}" for text in texts]

        embeddings = self.model.encode(
            prefixed_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embeddings.tolist()

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query must be a non-empty string")

        prefixed_text = f"query: {text}"

        embedding = self.model.encode(
            prefixed_text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embedding.tolist()
