"""FastAPI app: upload documents, ask questions, get answers with sources."""

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .embeddings import make_embedder
from .ingest import make_chunks
from .llm import NOT_FOUND, LLMClient, extractive_answer
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("rag")


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    n: int
    source: str
    page: int | None
    text: str
    score: float


class AskOut(BaseModel):
    answer: str
    mode: Literal["llm", "extractive"]
    note: str | None = None
    sources: list[Source]


def seed_samples(store: Store, settings: Settings) -> None:
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        store.add(make_chunks(path.name, path.read_bytes(), settings.chunk_size, settings.chunk_overlap))


def create_app(settings: Settings | None = None, llm_transport: httpx.BaseTransport | None = None) -> FastAPI:
    settings = settings or load_settings()
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder = make_embedder(settings.embedder, settings.st_model)
        app.state.store = Store(settings.data_dir, embedder)
        app.state.llm = LLMClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model, llm_transport)
        if settings.seed_samples and not app.state.store.chunks:
            seed_samples(app.state.store, settings)
        yield

    app = FastAPI(title="RAG Study Assistant", version="1.0.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        store: Store = app.state.store
        return {
            "status": "ok",
            "documents": len(store.documents()),
            "chunks": len(store.chunks),
            "embedder": store.embedder.name,
            "llm": settings.llm_model if app.state.llm.enabled else None,
        }

    @app.get("/api/documents")
    def list_documents():
        return app.state.store.documents()

    @app.post("/api/documents", status_code=201)
    async def upload(files: list[UploadFile] = File(...)):
        added = []
        for f in files:
            data = await f.read()
            if len(data) > settings.max_upload_mb * 1024 * 1024:
                raise HTTPException(413, f"'{f.filename}' is larger than {settings.max_upload_mb} MB.")
            try:
                chunks = make_chunks(f.filename or "upload.txt", data, settings.chunk_size, settings.chunk_overlap)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            with lock:
                new = app.state.store.add(chunks)
            added.append({"id": chunks[0].doc_id, "source": f.filename, "chunks": len(chunks), "new": new > 0})
        return {"added": added}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        with lock:
            if not app.state.store.delete(doc_id):
                raise HTTPException(404, "Document not found.")
        return {"deleted": doc_id}

    @app.post("/api/ask", response_model=AskOut)
    def ask(body: AskIn):
        hits = app.state.store.search(body.question, body.top_k or settings.top_k)
        sources = [Source(n=n, source=c["source"], page=c["page"], text=c["text"], score=s) for n, (c, s) in enumerate(hits, 1)]
        if not hits:
            return AskOut(answer=NOT_FOUND, mode="extractive", note="No documents uploaded yet.", sources=[])
        llm: LLMClient = app.state.llm
        if llm.enabled:
            try:
                return AskOut(answer=llm.answer(body.question, hits), mode="llm", sources=sources)
            except (httpx.HTTPError, KeyError, IndexError) as e:
                log.warning("LLM call failed, using extractive answer: %s", e)
                note = "The language model didn't respond, so this answer is quoted from the sources."
                return AskOut(answer=extractive_answer(body.question, hits), mode="extractive", note=note, sources=sources)
        note = "No LLM key set, so this answer is quoted from the sources."
        return AskOut(answer=extractive_answer(body.question, hits), mode="extractive", note=note, sources=sources)

    app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="ui")
    return app


app = create_app()
