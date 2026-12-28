# Portfolio RAG API (`portfolio-rag-api`)

Minimal, low-latency FastAPI RAG backend (ingestion + hybrid FAISS/BM25 retrieval + API routes) for Matan Elmaliach's portfolio.

## Structure

```text
api.py             # FastAPI app, lifespan warmup, /health, /ask, /reindex, /documents
src/
  config.py        # Settings (.env)
  rag/
    ingest.py      # Markdown/PDF loading, chunking, FAISS + BM25 index (content-hashed)
    router.py      # Deterministic 0ms query router (skips retrieval on small-talk)
    retrieval.py   # Hybrid RRF retrieval, TTL response cache, async LLM
documents/         # Synced portfolio Markdown knowledge base
scripts/
  sync_portfolio.py
tests/
  test_api.py
```

## Quick Start

```bash
uv sync --python 3.12
cp .env.example .env   # set OPENAI_API_KEY
uv run python api.py
```

## Routes

- `GET /health` — Index readiness, chunk count, provider, model
- `POST /ask` — RAG Q&A (accepts `question` / `query` / `userMessage` + `history` / `conversationHistory`)
- `POST /reindex` — Rebuild FAISS + BM25 index & clear cache
- `GET /documents` — List indexed source files

## Sync Portfolio Content

```bash
uv run python scripts/sync_portfolio.py --portfolio-dir ../matan2288-AI-Developer-portfolio-2026-main
curl -X POST http://127.0.0.1:8000/reindex
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```
