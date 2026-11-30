"""FastAPI service: POST /ask, GET /sources, GET /health, plus a tiny chat UI at /."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import __version__
from app.bedrock import BedrockChat, BedrockEmbedder
from app.config import get_settings
from app.rag import RagPipeline
from app.store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(
    title="GTA 6 RAG Assistant",
    version=__version__,
    description="Ask questions about Grand Theft Auto VI, answered from wiki sources with citations.",
)

STATIC = Path(__file__).parent / "static"


@lru_cache
def get_pipeline() -> RagPipeline:
    s = get_settings()
    return RagPipeline(s, BedrockEmbedder(s), BedrockChat(s), VectorStore(s))


Pipeline = Annotated[RagPipeline, Depends(get_pipeline)]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, examples=["Who is Lucia Caminos?"])
    top_k: int | None = Field(None, ge=1, le=20)


class Citation(BaseModel):
    n: int
    chunk_id: str
    title: str
    section: str
    source_url: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved: list[Citation]
    latency_ms: int
    usage: dict


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(pipeline: Pipeline):
    return {"status": "ok", "version": __version__, "chunks_indexed": pipeline.store.count()}


@app.get("/sources")
def sources(pipeline: Pipeline):
    return pipeline.store.sources()


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, pipeline: Pipeline):
    if pipeline.store.count() == 0:
        raise HTTPException(503, "Index is empty. Run `app.cli fetch` then `app.cli ingest`.")
    result = pipeline.ask(req.question, req.top_k)
    return AskResponse(**result.__dict__)
