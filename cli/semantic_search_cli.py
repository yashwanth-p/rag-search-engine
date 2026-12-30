import argparse
from lib.semantic_search import verify_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("verify", help="Verify the sentence transformer model")
    args = parser.parse_args()

    if args.command == "verify":
        verify_model()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
