"""Tests for health, RAG routes, auth, and portfolio document chunking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app, get_rag_service
from src.config import Settings, get_settings
from src.rag.ingest import load_chunks
from src.rag.router import route_query, should_retrieve


@dataclass
class _FakeBundle:
    chunks: list[str]
    document_count: int


class FakeRagService:
    def __init__(self) -> None:
        self.ready = True
        self.last_question: str | None = None
        self.last_history_len = 0

    def health_info(self) -> dict:
        return {
            "status": "ok" if self.ready else "degraded",
            "index_ready": self.ready,
            "chunk_count": 12 if self.ready else 0,
            "document_count": 5,
            "embeddings_provider": "openai",
            "model": "gpt-4.1-nano",
            "detail": None if self.ready else "Index not loaded yet",
        }

    async def ask(self, question: str, history=None, top_k=None):
        self.last_question = question
        self.last_history_len = len(history or [])
        return f"Answer for: {question}", ["profile.md", "experience.md"], False, 3.5

    async def reindex(self):
        return _FakeBundle(chunks=["c1", "c2"], document_count=5)

    def list_documents(self) -> list[str]:
        return ["profile.md", "experience.md"]


def _make_client(fake: FakeRagService, token: str | None = None) -> TestClient:
    settings = Settings(openai_api_key=None, api_auth_token=token)
    app.dependency_overrides[get_rag_service] = lambda: fake
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def fake() -> FakeRagService:
    return FakeRagService()


def test_health(fake):
    client = _make_client(fake)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert "X-Process-Time" in res.headers


def test_ask_portfolio_bff_payload(fake):
    client = _make_client(fake)
    res = client.post(
        "/ask",
        json={
            "question": "What is Matan's AI experience?",
            "history": [{"role": "user", "text": "Hi"}, {"role": "model", "text": "Hello!"}],
            "query": "What is Matan's AI experience?",
            "userMessage": "What is Matan's AI experience?",
            "conversationHistory": [],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == body["reply"]
    assert fake.last_history_len == 2


def test_ask_rejects_empty(fake):
    res = _make_client(fake).post("/ask", json={"question": "   "})
    assert res.status_code == 400


def test_reindex_and_documents(fake):
    client = _make_client(fake)
    assert client.post("/reindex").json()["chunk_count"] == 2
    assert client.get("/documents").json()["count"] == 2


def test_bearer_auth(fake):
    client = _make_client(fake, token="secret-token")
    assert client.post("/ask", json={"question": "Hi"}).status_code == 401
    assert (
        client.post(
            "/ask",
            json={"question": "Hi"},
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/ask",
            json={"question": "Hi"},
            headers={"Authorization": "Bearer secret-token"},
        ).status_code
        == 200
    )


def test_portfolio_documents_chunk():
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    chunks, files = load_chunks(docs_dir, Settings(documents_dir=str(docs_dir)))
    assert len(files) == 5
    assert len(chunks) >= 10


def test_query_router_skips_only_pure_smalltalk():
    assert should_retrieve("hi") is False
    assert should_retrieve("היי!") is False
    assert should_retrieve("תודה רבה") is False
    assert "מתן" in (route_query("שלום") or "")
    assert "Matan" in (route_query("thanks") or "")

    assert should_retrieve("היי, מה הניסיון של מתן ב-AI?") is True
    assert should_retrieve("Tell me about Okta") is True
    assert route_query("What certifications does Matan have?") is None
