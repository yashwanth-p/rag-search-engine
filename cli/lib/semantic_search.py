from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearch:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model

    def generate_embedding(self, text: str):
        if text is None or not text.strip():
            raise ValueError("Text must not be empty")

        return self.model.encode(text)


def embed_text(text: str) -> None:
    model = SentenceTransformer(MODEL_NAME)
    semantic_search = SemanticSearch(model)
    embedding = semantic_search.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_model() -> None:
    model = SentenceTransformer(MODEL_NAME)

    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

    text = "This is a test sentence."
    model.encode(text)
