import numpy as np

from embeddings.local import LocalEmbeddingModel

embedding_model = LocalEmbeddingModel()

documents = [
    "Affordable gaming laptop with powerful graphics",
    "Business laptop for office work",
    "Smartphone with long battery life",
]

document_vectors = embedding_model.embed_documents(documents)

query_vector = embedding_model.embed_query(
    "I need a budget gaming laptop"
)

# Calculate similarity with each document
for i, document_vector in enumerate(document_vectors):
    similarity = np.dot(document_vector, query_vector)

    print(f"Document {i + 1}: {similarity:.4f}")