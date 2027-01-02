import os
import json

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 200
DEFAULT_OVERLAP = 0


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


class SemanticSearch:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model
        self.embeddings = None
        self.documents = None # [{id:"", title:"", descrition:""}]
        self.document_map = {} # id -> document

    def build_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        movie_texts = []

        for document in documents:
            self.document_map[document["id"]] = document
            movie_texts.append(f"{document['title']}: {document['description']}")

        self.embeddings = self.model.encode(movie_texts, show_progress_bar=True)
        np.save("cache/movie_embeddings.npy", self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents = documents
        self.document_map = {}
        for document in documents:
            self.document_map[document["id"]] = document

        embeddings_path = "cache/movie_embeddings.npy"
        if os.path.exists(embeddings_path):
            self.embeddings = np.load(embeddings_path)
            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)

    def generate_embedding(self, text: str):
        if text is None or not text.strip():
            raise ValueError("Text must not be empty")

        return self.model.encode(text)

    def search(self, query: str, limit: int) -> list[dict]:
        if self.embeddings is None:
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )

        query_embedding = self.generate_embedding(query)
        results = []
        for document, document_embedding in zip(self.documents, self.embeddings):
            similarity = cosine_similarity(document_embedding, query_embedding)
            results.append(
                {
                    "score": similarity,
                    "title": document["title"],
                    "description": document["description"],
                }
            )

        results.sort(key=lambda result: result["score"], reverse=True)
        return results[:limit]


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    if chunk_size < 1:
        raise ValueError("Chunk size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be at least 0 and less than the chunk size")

    words = text.split()
    chunks = []
    for start in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[start : start + chunk_size]))
        # Stop at the last word, or the next chunk would only repeat the overlap
        if start + chunk_size >= len(words):
            break

    return chunks


def embed_text(text: str) -> None:
    embedding = embed_query_text(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape}")


def embed_query_text(query: str):
    model = SentenceTransformer(MODEL_NAME)
    semantic_search = SemanticSearch(model)
    return semantic_search.generate_embedding(query)


def search(query: str, limit: int) -> list[dict]:
    model = SentenceTransformer(MODEL_NAME)
    semantic_search = SemanticSearch(model)

    with open("data/movies.json", encoding="utf-8") as movies_file:
        documents = json.load(movies_file)["movies"]

    semantic_search.load_or_create_embeddings(documents)
    return semantic_search.search(query, limit)


def verify_embeddings() -> None:
    model = SentenceTransformer(MODEL_NAME)
    semantic_search = SemanticSearch(model)

    with open("data/movies.json", encoding="utf-8") as movies_file:
        documents = json.load(movies_file)["movies"]

    embeddings = semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def verify_model() -> None:
    model = SentenceTransformer(MODEL_NAME)

    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

    text = "This is a test sentence."
    model.encode(text)
