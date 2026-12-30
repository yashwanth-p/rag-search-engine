import string
from nltk.stem import PorterStemmer


PUNCTUATION = str.maketrans("", "", string.punctuation)
STEMMER = PorterStemmer()
STOPWORDS: set[str] = set()


def normalize_tokens(text: str) -> list[str]:
    return text.lower().translate(PUNCTUATION).split()


def load_stopwords(path: str) -> set[str]:
    global STOPWORDS
    stopwords = set()
    with open(path, encoding="utf-8") as stopwords_file:
        for line in stopwords_file:
            stopwords.update(normalize_tokens(line))

    STOPWORDS = stopwords
    return STOPWORDS


def preprocess_tokens(text: str) -> list[str]:
    tokens = []
    for token in normalize_tokens(text):
        if token not in STOPWORDS:
            tokens.append(STEMMER.stem(token))

    return tokens


def term_to_token(term: str) -> str:
    tokens = preprocess_tokens(term)
    if not tokens:
        return ""

    return tokens[0]
