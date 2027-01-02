import argparse
from lib.semantic_search import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    chunk_text,
    embed_chunks,
    embed_query_text,
    embed_text,
    search,
    semantic_chunk_text,
    verify_embeddings,
    verify_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("verify", help="Verify the sentence transformer model")
    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Generate an embedding for a search query"
    )
    embed_query_parser.add_argument("query", type=str, help="Query text to embed")
    subparsers.add_parser(
        "verify-embeddings", help="Verify movie embeddings"
    )
    search_parser = subparsers.add_parser("search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, default=5)
    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into chunks of a fixed number of words"
    )
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Words per chunk"
    )
    chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Words repeated from the end of the previous chunk",
    )
    semantic_chunk_parser = subparsers.add_parser(
        "semantic-chunk", help="Split text into chunks of whole sentences"
    )
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=DEFAULT_MAX_CHUNK_SIZE,
        help="Maximum sentences per chunk",
    )
    semantic_chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_OVERLAP,
        help="Sentences repeated from the end of the previous chunk",
    )
    subparsers.add_parser(
        "embed-chunks", help="Generate embeddings for movie description chunks"
    )
    args = parser.parse_args()

    if args.command == "verify":
        verify_model()
    elif args.command == "embed-text":
        embed_text(args.text)
    elif args.command == "embed-query":
        embedding = embed_query_text(args.query)
        print(f"Text: {args.query}")
        print(f"First 3 dimensions: {embedding[:3]}")
        print(f"Dimensions: {embedding.shape[0]}")
    elif args.command == "verify-embeddings":
        verify_embeddings()
    elif args.command == "search":
        results = search(args.query, args.limit)
        for rank, result in enumerate(results, start=1):
            print(f"{rank}. {result['title']} (score: {result['score']:.4f})")
            # print(f"  {result['description']}")
    elif args.command == "chunk":
        chunks = chunk_text(args.text, args.chunk_size, args.overlap)
        print(f"Chunking {len(args.text)} characters")
        for number, chunk in enumerate(chunks, start=1):
            print(f"{number}. {chunk}")
    elif args.command == "semantic-chunk":
        chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
        print(f"Semantically chunking {len(args.text)} characters")
        for number, chunk in enumerate(chunks, start=1):
            print(f"{number}. {chunk}")
    elif args.command == "embed-chunks":
        embed_chunks()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
