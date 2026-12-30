import pickle
import json
import math
import os
from collections import Counter

from lib.text_processing import load_stopwords, preprocess_tokens


BM25_K1 = 1.5
BM25_B = 0.75


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, str] = {}
        self.term_frequencies: dict[int, Counter[str]] = {}
        self.doc_lengths: dict[int, int] = {}

    def __add_document(self, doc_id: int, text: str) -> None:
        self.docmap[doc_id] = text
        tokens = preprocess_tokens(text)
        self.term_frequencies[doc_id] = Counter(tokens)
        self.doc_lengths[doc_id] = len(tokens)
        for token in self.term_frequencies[doc_id]:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)

    def get_tf(self, doc_id: int, term: str) -> int:
        document_frequencies = self.term_frequencies.get(doc_id)
        if document_frequencies is None:
            return 0

        return document_frequencies.get(term, 0)

    def get_average_document_length(self) -> float:
        if not self.doc_lengths:
            return 0

        total_length = sum(self.doc_lengths.values())
        return total_length / len(self.doc_lengths)

    def get_bm25_tf(
        self,
        doc_id: int,
        term: str,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> float:
        term_frequency = self.get_tf(doc_id, term)
        average_document_length = self.get_average_document_length()
        if average_document_length == 0:
            return 0

        document_length = self.doc_lengths.get(doc_id, 0)
        length_norm = 1 - b + b * (document_length / average_document_length)
        return (term_frequency * (k1 + 1)) / (
            term_frequency + k1 * length_norm
        )

    def get_idf(self, term: str) -> float:
        total_document_count = len(self.docmap)
        matching_document_count = len(self.index.get(term, set()))
        return math.log(
            (total_document_count + 1) / (matching_document_count + 1)
        )

    def get_bm25_idf(self, term: str) -> float:
        total_document_count = len(self.docmap)
        matching_document_count = len(self.index.get(term, set()))
        numerator = total_document_count - matching_document_count + 0.5
        denominator = matching_document_count + 0.5
        return math.log(numerator / denominator + 1)

    def bm25(self, doc_id: int, term: str) -> float:
        term_frequency = self.get_bm25_tf(doc_id, term)
        inverse_document_frequency = self.get_bm25_idf(term)
        return term_frequency * inverse_document_frequency

    def bm25_search(self, query: str, limit: int) -> list[tuple[int, float]]:
        query_tokens = preprocess_tokens(query)
        scores: dict[int, float] = {}

        for token in query_tokens:
            document_ids = self.index.get(token, set())
            for doc_id in document_ids:
                if doc_id not in scores:
                    scores[doc_id] = 0
                scores[doc_id] += self.bm25(doc_id, token)

        ranked_documents = sorted(
            scores.items(),
            key=lambda result: (-result[1], result[0]),
        )
        return ranked_documents[:limit]

    def get_documents(self, term: str) -> list[int]:
        matching_documents = set()
        for indexed_token, doc_ids in self.index.items():
            if term in indexed_token:
                matching_documents.update(doc_ids)

        return sorted(matching_documents)

    def build(self, movies: list[dict]) -> None:
        for movie in movies:
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(movie["id"], text)

    def save(self) -> None:
        os.makedirs("cache", exist_ok=True)

        with open("cache/index.pkl", "wb") as index_file:
            pickle.dump(self.index, index_file)

        with open("cache/docmap.pkl", "wb") as docmap_file:
            pickle.dump(self.docmap, docmap_file)

        with open("cache/term_frequencies.pkl", "wb") as term_frequencies_file:
            pickle.dump(self.term_frequencies, term_frequencies_file)

        with open("cache/doc_lengths.pkl", "wb") as doc_lengths_file:
            pickle.dump(self.doc_lengths, doc_lengths_file)

    def load(self) -> None:
        with open("cache/index.pkl", "rb") as index_file:
            self.index = pickle.load(index_file)

        with open("cache/docmap.pkl", "rb") as docmap_file:
            self.docmap = pickle.load(docmap_file)

        with open("cache/term_frequencies.pkl", "rb") as term_frequencies_file:
            self.term_frequencies = pickle.load(term_frequencies_file)

        with open("cache/doc_lengths.pkl", "rb") as doc_lengths_file:
            self.doc_lengths = pickle.load(doc_lengths_file)


def build_command() -> None:
    with open("data/movies.json", encoding="utf-8") as movies_file:
        movies = json.load(movies_file)["movies"]

    load_stopwords("data/stopwords.txt")
    inverted_index = InvertedIndex()
    inverted_index.build(movies)
    inverted_index.save()
