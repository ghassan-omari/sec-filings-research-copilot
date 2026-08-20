from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(url="http://localhost:6333")
embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def retrieve(question: str, collection_name: str = "demo", top_k: int = 5):
    question_vector = embedding_model.encode(question, show_progress_bar=False)
    search_response = qdrant_client.query_points(
        collection_name=collection_name,
        query=question_vector.tolist(),
        limit=top_k,
    )
    return [match.payload for match in search_response.points]