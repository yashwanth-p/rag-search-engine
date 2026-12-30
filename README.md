# RAG Search Engine

A movie search engine that I'm building while taking the
[Learn Retrieval Augmented Generation](https://www.boot.dev/courses/learn-retrieval-augmented-generation)
course on [Boot.dev](https://www.boot.dev/u/cloudyleague94).

## What it does so far

- **Keyword search:** text preprocessing (punctuation, stop words, stemming) and an inverted index
- **Ranking:** TF-IDF and BM25
- **Semantic search:** just started, currently loads and checks the `all-MiniLM-L6-v2` embedding model

## Usage

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/), and `data/movies.json` and
`data/stopwords.txt`, which aren't included in this repo.

```sh
uv run cli/keyword_search_cli.py build
uv run cli/keyword_search_cli.py bm25search "space adventure"
uv run cli/semantic_search_cli.py verify
```

## Setup after cloning

Turn on the pre-commit hook that blocks secrets from being committed
(needs [gitleaks](https://github.com/gitleaks/gitleaks)):

```sh
git config core.hooksPath .githooks
```

Keep API keys in `.env`, which git ignores. `.env.example` lists the variable names.
