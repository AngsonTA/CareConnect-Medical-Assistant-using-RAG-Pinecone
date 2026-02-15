import os
import time
import json
from pinecone import Pinecone, ServerlessSpec
from model import EmbeddingModel


class RAG:
    """
    Retrieval Augmented Generation (RAG) using Pinecone Vector Database
    """

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.index = self._initialize_pinecone()

    # --------------------------------------------------
    # Pinecone Initialization
    # --------------------------------------------------
    def _initialize_pinecone(self):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "PINECONE_API_KEY environment variable not set"
            )

        pc = Pinecone(api_key=api_key)

        index_name = "careconnect-knowledge"
        dimension = 384  # MUST match embedding model
        metric = "cosine"

        existing_indexes = [idx["name"] for idx in pc.list_indexes()]

        if index_name not in existing_indexes:
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            # wait for index to be ready
            time.sleep(10)

        return pc.Index(index_name)

    # --------------------------------------------------
    # Insert / Update Knowledge into Pinecone
    # --------------------------------------------------
    def upsert_documents(self, documents):
        """
        documents: list of dicts

        Example:
        [
            {
                "id": "1",
                "text": "What is hypertension?",
                "metadata": {
                    "answer": "Hypertension is high blood pressure..."
                }
            }
        ]
        """

        texts = [doc["text"] for doc in documents]
        embeddings = self.embedding_model.create_embeddings(texts)

        vectors = []
        for i, doc in enumerate(documents):
            vectors.append(
                (
                    doc["id"],
                    embeddings[i],
                    doc.get("metadata", {})
                )
            )

        self.index.upsert(vectors=vectors)

    # --------------------------------------------------
    # Load data from JSON and upsert
    # --------------------------------------------------
    def upsert_from_json(self, json_path):
        """
        Load medical data from a JSON file and store in Pinecone.

        JSON format:
        [
          {
            "id": "1",
            "question": "...",
            "answer": "...",
            "disease": "..."
          }
        ]
        """

        with open(json_path, "r") as f:
            data = json.load(f)

        documents = []
        for item in data:
            documents.append({
                "id": item["id"],
                "text": item["question"],
                "metadata": {
                    "answer": item["answer"],
                    "disease": item.get("disease", "")
                }
            })

        self.upsert_documents(documents)

    # --------------------------------------------------
    # Vector Search
    # --------------------------------------------------
    def search(self, query, top_k=3, score_threshold=0.3):
        """
        Search Pinecone using vector similarity

        Args:
            query (str): user question
            top_k (int): number of results
            score_threshold (float): minimum similarity score

        Returns:
            str: best medical answer
        """

        query_embedding = self.embedding_model.create_embeddings([query])[0]

        result = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )

        if not result["matches"]:
            return "No relevant medical information found."

        best_match = result["matches"][0]

        if best_match["score"] < score_threshold:
            return "Low confidence result. Please consult a qualified doctor."

        metadata = best_match.get("metadata", {})
        answer = metadata.get("answer")

        if not answer:
            return "Relevant context found, but no answer available."

        return answer
