"""Simple FastAPI server for Matan's Portfolio RAG.

uv run python api.py
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Who is Matan?"}'
"""

from __future__ import annotations

import hmac
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.rag.retrieval import RagService

logger = logging.getLogger("matan_rag")
_bearer = HTTPBearer(auto_error=False)
settings = get_settings()


class AskBody(BaseModel):
    """Accepts both `question` and portfolio BFF fields (`userMessage`, `history`)."""

    model_config = ConfigDict(extra="ignore")

    question: str | None = Field(default=None, max_length=1500)
    query: str | None = Field(default=None, max_length=1500)
    userMessage: str | None = Field(default=None, max_length=1500)  # noqa: N815
    history: list[dict[str, Any]] = Field(default_factory=list)
    conversationHistory: list[dict[str, Any]] = Field(default_factory=list)  # noqa: N815
    top_k: int | None = Field(default=None, ge=1, le=20)


def get_rag_service(request: Request) -> RagService:
    return request.app.state.rag_service


def verify_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    active_settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    expected = active_settings.auth_token
    if not expected:
        return
    if not credentials or credentials.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing Authorization header")
    if not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid API token")


@asynccontextmanager
async def lifespan(application: FastAPI):
    service = RagService(settings)
    application.state.rag_service = service
    try:
        bundle = await service.warmup(force=False)
        logger.info("RAG ready: %d chunks from %d docs", len(bundle.chunks), bundle.document_count)
    except Exception as exc:
        logger.warning("RAG warmup skipped/failed: %s", exc)
    yield


app = FastAPI(title="Matan Portfolio RAG API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.perf_counter() - start:.4f}s"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
async def health(service: Annotated[RagService, Depends(get_rag_service)]):
    return service.health_info()


@app.post("/ask", dependencies=[Depends(verify_token)])
async def ask(
    body: AskBody,
    service: Annotated[RagService, Depends(get_rag_service)],
):
    question = next(
        (q.strip() for q in (body.question, body.query, body.userMessage) if q and q.strip()),
        "",
    )
    if not question:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "question is required")

    history = body.history or body.conversationHistory
    try:
        answer_text, sources, cached, latency_ms = await service.ask(
            question=question,
            history=history,
            top_k=body.top_k,
        )
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"RAG error: {exc}") from exc

    return {
        "answer": answer_text,
        "reply": answer_text,
        "sources": sources,
        "cached": cached,
        "latency_ms": latency_ms,
    }


@app.post("/reindex", dependencies=[Depends(verify_token)])
async def reindex(
    service: Annotated[RagService, Depends(get_rag_service)],
    active_settings: Annotated[Settings, Depends(get_settings)],
):
    try:
        bundle = await service.reindex()
    except Exception as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return {
        "status": "ok",
        "provider": active_settings.embeddings_provider.value,
        "chunk_count": len(bundle.chunks),
        "document_count": bundle.document_count,
    }


@app.get("/documents", dependencies=[Depends(verify_token)])
async def documents(service: Annotated[RagService, Depends(get_rag_service)]):
    docs = service.list_documents()
    return {"count": len(docs), "documents": docs}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port)
