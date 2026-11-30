"""Vector store backed by a local, persistent ChromaDB collection.

We compute embeddings ourselves (Bedrock Titan) and hand Chroma the vectors, so the
store is just storage + nearest-neighbour search. Swapping to OpenSearch Serverless,
pgvector on Aurora, or Bedrock Knowledge Bases means replacing only this file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chromadb

from app.config import Settings
from app.documents import Chunk


@dataclass
class Hit:
    chunk_id: str
    text: str
    score: float  # cosine similarity, 1.0 = identical
    metadata: dict


class VectorStore:
    def __init__(self, settings: Settings, client: chromadb.ClientAPI | None = None):
        self.client = client or chromadb.PersistentClient(path=str(settings.chroma_dir))
        # One collection per embedding model: vectors from different models (or dimensions)
        # can't be compared, so switching models gives you a fresh index instead of an error.
        model_tag = re.sub(r"[^a-zA-Z0-9_-]", "-", settings.bedrock_embed_model_id)
        name = f"{settings.collection_name}-{model_tag}-{settings.embed_dimensions}"[:63].strip("-_")
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": "cosine",
                "embed_model": settings.bedrock_embed_model_id,
                "dimensions": settings.embed_dimensions,
            },
        )

    def count(self) -> int:
        return self.collection.count()

    def doc_hashes(self) -> dict[str, str]:
        """doc_id -> content_hash for everything already indexed (used to skip unchanged pages)."""
        got = self.collection.get(include=["metadatas"])
        return {m["doc_id"]: m["content_hash"] for m in got["metadatas"]}

    def delete_doc(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[c.metadata for c in chunks],
        )

    def search(self, vector: list[float], k: int) -> list[Hit]:
        if self.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[vector],
            n_results=min(k, self.count()),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(chunk_id=cid, text=doc, score=1.0 - dist, metadata=meta)
            for cid, doc, meta, dist in zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
                strict=True,
            )
        ]

    def sources(self) -> list[dict]:
        got = self.collection.get(include=["metadatas"])
        seen: dict[str, dict] = {}
        for m in got["metadatas"]:
            entry = seen.setdefault(
                m["doc_id"],
                {
                    "doc_id": m["doc_id"],
                    "title": m["title"],
                    "source_url": m["source_url"],
                    "fetched_at": m["fetched_at"],
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return sorted(seen.values(), key=lambda e: e["title"])
