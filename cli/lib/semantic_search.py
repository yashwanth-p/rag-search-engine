import os
import json
import re

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 200
DEFAULT_MAX_CHUNK_SIZE = 4
DEFAULT_OVERLAP = 0


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


class SemanticSearch:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)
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


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        all_chunks = []
        chunk_metadata = []

        for movie_idx, document in enumerate(documents):
            self.document_map[document["id"]] = document

            # An empty description gives no chunks, so that movie is skipped
            chunks = semantic_chunk_text(
                document["description"], max_chunk_size=4, overlap=1
            )
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                chunk_metadata.append({"movie_idx": movie_idx, "chunk_idx": chunk_idx})

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        with open("cache/chunk_metadata.json", "w", encoding="utf-8") as metadata_file:
            json.dump({"chunks": chunk_metadata}, metadata_file, indent=2)

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {}
        for document in documents:
            self.document_map[document["id"]] = document

        embeddings_path = "cache/chunk_embeddings.npy"
        metadata_path = "cache/chunk_metadata.json"
        if os.path.exists(embeddings_path) and os.path.exists(metadata_path):
            self.chunk_embeddings = np.load(embeddings_path)
            with open(metadata_path, encoding="utf-8") as metadata_file:
                self.chunk_metadata = json.load(metadata_file)["chunks"]
            if len(self.chunk_embeddings) == len(self.chunk_metadata):
                return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)


def group_into_chunks(parts: list[str], chunk_size: int, overlap: int) -> list[str]:
    if chunk_size < 1:
        raise ValueError("Chunk size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be at least 0 and less than the chunk size")

    chunks = []
    for start in range(0, len(parts), chunk_size - overlap):
        chunks.append(" ".join(parts[start : start + chunk_size]))
        # Stop at the last part, or the next chunk would only repeat the overlap
        if start + chunk_size >= len(parts):
            break

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    return group_into_chunks(text.split(), chunk_size, overlap)


def semantic_chunk_text(
    text: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    return group_into_chunks(sentences, max_chunk_size, overlap)


def embed_text(text: str) -> None:
    embedding = embed_query_text(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape}")


def embed_query_text(query: str):
    semantic_search = SemanticSearch(MODEL_NAME)
    return semantic_search.generate_embedding(query)


def search(query: str, limit: int) -> list[dict]:
    semantic_search = SemanticSearch(MODEL_NAME)

    with open("data/movies.json", encoding="utf-8") as movies_file:
        documents = json.load(movies_file)["movies"]

    semantic_search.load_or_create_embeddings(documents)
    return semantic_search.search(query, limit)


def verify_embeddings() -> None:
    semantic_search = SemanticSearch(MODEL_NAME)

    with open("data/movies.json", encoding="utf-8") as movies_file:
        documents = json.load(movies_file)["movies"]

    embeddings = semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def embed_chunks() -> None:
    semantic_search = ChunkedSemanticSearch(MODEL_NAME)

    with open("data/movies.json", encoding="utf-8") as movies_file:
        documents = json.load(movies_file)["movies"]

    embeddings = semantic_search.load_or_create_chunk_embeddings(documents)
    print(f"Generated {len(embeddings)} chunked embeddings")


def verify_model() -> None:
    model = SentenceTransformer(MODEL_NAME)

    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

    text = "This is a test sentence."
    model.encode(text)
