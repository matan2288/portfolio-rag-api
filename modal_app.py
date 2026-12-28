"""Modal deployment for Matan's Portfolio RAG API.

Deploy:
    modal deploy modal_app.py
"""

from __future__ import annotations

import modal

app = modal.App("matan-portfolio-rag")

volume = modal.Volume.from_name("matan-rag-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastapi[standard]>=0.115.0",
        "pydantic>=2.10.0",
        "pydantic-settings>=2.7.0",
        "langchain-core>=0.3.0",
        "langchain-openai>=0.3.0",
        "langchain-community>=0.3.0",
        "langchain-text-splitters>=0.3.0",
        "faiss-cpu>=1.9.0",
        "pypdf>=5.0.0",
        "rank-bm25>=0.2.2",
    )
    .workdir("/app")
    .add_local_file("api.py", "/app/api.py")
    .add_local_dir("src", "/app/src")
    .add_local_dir("documents", "/app/documents")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("matan-portfolio-rag-env")],
    volumes={"/app/data": volume},
    scaledown_window=300,
)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def fastapi_app():
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from api import app as asgi_app

    return asgi_app
