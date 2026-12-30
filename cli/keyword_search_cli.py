import argparse
import json
from lib.keyword_search import BM25_B, BM25_K1, InvertedIndex, build_command
from lib.text_processing import load_stopwords, preprocess_tokens, term_to_token


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using BM25 ranking"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("--limit", type=int, default=5)
    subparsers.add_parser("build", help="Build and save the movie search index")
    tf_parser = subparsers.add_parser("tf", help="Show a term frequency for a document")
    tf_parser.add_argument("doc_id", type=int, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Term to look up")
    idf_parser = subparsers.add_parser("idf", help="Show inverse document frequency for a term")
    idf_parser.add_argument("term", type=str, help="Term to look up")
    bm25idf_parser = subparsers.add_parser(
        "bm25idf", help="Show BM25 inverse document frequency for a term"
    )
    bm25idf_parser.add_argument("term", type=str, help="Term to look up")
    tfidf_parser = subparsers.add_parser("tfidf", help="Show TF-IDF for a document and term")
    tfidf_parser.add_argument("doc_id", type=int, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Term to look up")
    bm25tf_parser = subparsers.add_parser("bm25tf", help="Show BM25 term frequency")
    bm25tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25tf_parser.add_argument("term", type=str, help="Term to look up")
    bm25tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1)
    bm25tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B)

    args = parser.parse_args()

    match args.command:
        case "search":
            print("Searching for:", args.query)
            with open("data/movies.json", encoding="utf-8") as movies_file:
                movies = json.load(movies_file)["movies"]

            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            query_tokens = preprocess_tokens(args.query)
            matching_ids = set()
            for query_token in query_tokens:
                matching_ids.update(inverted_index.get_documents(query_token))

            titles_by_id = {movie["id"]: movie["title"] for movie in movies}
            for doc_id in sorted(matching_ids)[:5]:
                print(f"{doc_id}: {titles_by_id[doc_id]}")
        case "bm25search":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            results = inverted_index.bm25_search(args.query, args.limit)

            with open("data/movies.json", encoding="utf-8") as movies_file:
                movies = json.load(movies_file)["movies"]
            titles_by_id = {movie["id"]: movie["title"] for movie in movies}

            for rank, (doc_id, score) in enumerate(results, start=1):
                print(f"{rank}. ({doc_id}) {titles_by_id[doc_id]} - Score: {score:.2f}")
        case "build":
            build_command()
        case "tf":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            token = term_to_token(args.term)
            frequency = inverted_index.get_tf(args.doc_id, token)
            print(f"Document ID: {args.doc_id}, Term: {args.term}, Term frequency: {frequency}")
        case "idf":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            token = term_to_token(args.term)
            idf = inverted_index.get_idf(token)
            print(f"Term: {args.term}, IDF: {idf:.2f}")
        case "bm25idf":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            token = term_to_token(args.term)
            bm25_idf = inverted_index.get_bm25_idf(token)
            print(f"Term: {args.term}, BM25 IDF: {bm25_idf:.2f}")
        case "tfidf":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            token = term_to_token(args.term)
            term_frequency = inverted_index.get_tf(args.doc_id, token)
            inverse_document_frequency = inverted_index.get_idf(token)
            tfidf = term_frequency * inverse_document_frequency
            print(f"Document ID: {args.doc_id}, Term: {args.term}, TF-IDF: {tfidf:.2f}")
        case "bm25tf":
            load_stopwords("data/stopwords.txt")
            inverted_index = InvertedIndex()
            inverted_index.load()
            token = term_to_token(args.term)
            bm25_tf = inverted_index.get_bm25_tf(args.doc_id, token, args.k1, args.b)
            print(f"Document ID: {args.doc_id}, Term: {args.term}, BM25 TF: {bm25_tf:.2f}")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
