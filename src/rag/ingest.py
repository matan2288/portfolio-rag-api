"""Document ingestion, Markdown-aware chunking, and FAISS + BM25 index management."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

from src.config import EmbeddingsProvider, Settings

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0590-\u05ff+#.-]+")


@dataclass
class IndexBundle:
    vector_store: FAISS
    bm25: BM25Okapi
    chunks: list[Document]
    document_count: int


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def list_source_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def _corpus_hash(files: list[Path], settings: Settings) -> str:
    h = hashlib.sha256()
    h.update(
        f"{settings.embeddings_provider}:{settings.embedding_model}:{settings.chunk_size}".encode()
    )
    for path in files:
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _read_text(path: Path) -> str:
    if path.suffix.lower() != ".pdf":
        return path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)


def _embeddings(settings: Settings):
    if settings.embeddings_provider == EmbeddingsProvider.LOCAL:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=settings.local_embedding_model)
    if not settings.openai_key:
        raise RuntimeError("OPENAI_API_KEY is not configured in .env")
    return OpenAIEmbeddings(model=settings.embedding_model, **settings.openai_kwargs())


def load_chunks(folder: Path, settings: Settings) -> tuple[list[Document], list[Path]]:
    files = list_source_files(folder)
    if not files:
        raise ValueError(f"No .md, .txt, or .pdf files found in {folder}")

    docs = [
        Document(page_content=text, metadata={"source": path.name})
        for path in files
        if (text := _read_text(path).strip())
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        raise ValueError(f"No extractable text found in {folder}")
    return chunks, files


def build_or_load_index(settings: Settings, *, force: bool = False) -> IndexBundle:
    chunks, files = load_chunks(settings.documents_path, settings)
    digest = _corpus_hash(files, settings)
    index_path = settings.store_path / f"faiss_{settings.embeddings_provider.value}"
    hash_file = index_path / "corpus.sha256"

    embeddings = _embeddings(settings)
    can_reuse = (
        not force
        and (index_path / "index.faiss").exists()
        and hash_file.exists()
        and hash_file.read_text(encoding="utf-8").strip() == digest
    )

    if can_reuse:
        store = FAISS.load_local(str(index_path), embeddings, allow_dangerous_deserialization=True)
    else:
        store = FAISS.from_documents(chunks, embeddings)
        index_path.mkdir(parents=True, exist_ok=True)
        store.save_local(str(index_path))
        hash_file.write_text(digest + "\n", encoding="utf-8")

    bm25 = BM25Okapi([tokenize(doc.page_content) for doc in chunks])
    return IndexBundle(vector_store=store, bm25=bm25, chunks=chunks, document_count=len(files))
