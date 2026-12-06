![Ask Your Documents](banner.png)

# rag-docs-qa

**Ask questions over your own documents and get answers with citations — a small, complete RAG pipeline in pure Python.**

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Dependencies](https://img.shields.io/badge/dependencies-none%20for%20the%20demo-brightgreen.svg)

Retrieval-Augmented Generation (RAG) is how you make a language model answer
from *your* data instead of its training data. This project implements the
whole loop — chunking, embeddings, vector search, grounded answering — in
plain Python with no framework, so every step is visible and explainable.
It runs fully offline with zero API keys; add a key and it switches to real
embeddings and a real chat model.

## What it does

- Splits documents into overlapping chunks so answers are never cut in half
- Embeds chunks locally (hashing embedder) or via any OpenAI-compatible API
- Stores vectors in a JSON file, or in Postgres + pgvector when `DATABASE_URL` is set
- Answers questions using **only** the retrieved chunks, with `[source#n]` citations
- Refuses to invent: with no matching chunks it says it does not know

## Demo

```console
$ python main.py ingest docs/
Indexed 2 chunks.

$ python main.py ask "How many days of paid leave do staff get?"
{
  "answer": "Every team member gets 20 days of paid leave per year, plus 10 days of paid sick leave. [company-handbook.md#0]",
  "sources": ["company-handbook.md#0", "company-handbook.md#1"],
  "scores": [0.27, 0.12]
}
```

## Architecture

```mermaid
flowchart LR
    A[Documents .md / .txt] --> B[Chunker<br/>paragraph split + overlap]
    B --> C[Embedder<br/>local hashing or API]
    C --> D[Vector store<br/>JSON file or pgvector]
    Q[Question] --> C
    D --> E[Top-k retrieval]
    E --> F[LLM<br/>answer only from context]
    F --> G[Answer + citations]
```

## Quick start

```bash
git clone https://github.com/Butterfly-ai-studios/rag-docs-qa.git
cd rag-docs-qa
python main.py ingest docs/
python main.py ask "How many days of paid leave do staff get?"
python -m unittest discover -s tests   # run the tests
```

That is the whole demo — no installs, no keys. To use a real model, copy
`.env.example` to `.env`, set `LLM_API_KEY`, and export the variables
(or load them with your shell tool of choice) before running.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | *(empty = offline mode)* | Enables real embeddings + chat model |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint |
| `CHAT_MODEL` | `gpt-4o-mini` | Chat model for answers |
| `EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `DATABASE_URL` | *(empty = JSON store)* | Postgres DSN for the pgvector store |

## How this maps to a production system

This is a miniature of the RAG pipeline behind [Foundqio](https://foundqio.ca),
the AI SEO SaaS I built. Production adds what a demo should not hide:

- **Tenant isolation** — every pgvector query is filtered by `tenant_id`
- **Hybrid search** — vector similarity combined with keyword ranking, then a reranker
- **Freshness** — scheduled re-crawls and re-embedding when source pages change
- **Cost control** — per-workspace token budgets in front of the chat model

The interfaces here (`Embedder`, `VectorStore`, `LLM`) are the seams where
those production pieces plug in.

## Project structure

```
rag_docs_qa/
  chunker.py     paragraph-aware splitting with overlap
  embedders.py   local hashing embedder + OpenAI-compatible embedder
  store.py       JSON vector store + pgvector store (same interface)
  llm.py         offline extractive answerer + OpenAI-compatible client
  pipeline.py    ingest + ask, wiring the pieces together
main.py          CLI: ingest / ask
docs/            sample document to query
tests/           unit tests (chunking + end-to-end offline answer)
```

## License

MIT — see [LICENSE](LICENSE).

---
Built by [Masud Hossen](https://github.com/Butterfly-ai-studios) — AI product builder (VOOQIO, Foundqio). Part of a 10-project AI engineering portfolio.
