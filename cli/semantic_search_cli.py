import argparse
from lib.semantic_search import embed_text, verify_embeddings, verify_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("verify", help="Verify the sentence transformer model")
    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Generate an embedding for text"
    )
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    subparsers.add_parser(
        "verify-embeddings", help="Verify movie embeddings"
    )
    args = parser.parse_args()

    if args.command == "verify":
        verify_model()
    elif args.command == "embed-text":
        embed_text(args.text)
    elif args.command == "verify-embeddings":
        verify_embeddings()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
