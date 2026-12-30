from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


class SemanticSearch:
    def __init__(self, model: SentenceTransformer) -> None:
        self.model = model


def verify_model() -> None:
    model = SentenceTransformer(MODEL_NAME)

    print(f"Model loaded: {model}")
    print(f"Max sequence length: {model.max_seq_length}")

    text = "This is a test sentence."
    model.encode(text)
