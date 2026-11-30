"""Test fixtures: a fake embedder and chat model so tests run offline with no AWS account."""

from __future__ import annotations

import hashlib
import math
import re
import uuid

import chromadb
import pytest

from app.config import Settings
from app.documents import Document
from app.rag import RagPipeline
from app.store import VectorStore

DIM = 256


class FakeEmbedder:
    """Bag-of-words hashed into a fixed vector: crude, deterministic, good enough to test retrieval."""

    def __init__(self):
        self.calls = 0

    def embed(self, texts, purpose="index"):
        self.calls += len(texts)
        self.last_purpose = purpose
        out = []
        for t in texts:
            v = [0.0] * DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


class FakeChat:
    def __init__(self, reply="Jason and Lucia are the protagonists [1]."):
        self.reply = reply
        self.last_user = None

    def generate(self, system, user):
        self.last_user = user
        return {"text": self.reply, "usage": {"inputTokens": 10, "outputTokens": 5}}


DOCS = [
    Document(
        doc_id="gtawiki__grand_theft_auto_vi",
        title="Grand Theft Auto VI (GTA Wiki)",
        text=(
            "# Grand Theft Auto VI\n\nGrand Theft Auto VI is set in the state of Leonida, "
            "based on Florida.\n\n## Protagonists\n\nThe two playable protagonists are "
            "Jason Duval and Lucia Caminos.\n\n## Release\n\nThe game released on "
            "November 19, 2026 for PlayStation 5 and Xbox Series X|S."
        ),
        source_url="https://gta.wiki/w/Grand_Theft_Auto_VI",
        fetched_at="2026-11-29",
    ),
    Document(
        doc_id="gtawiki__vice_city",
        title="Vice City (GTA Wiki)",
        text="# Vice City\n\nVice City is a fictional city modeled after Miami, inside Leonida.",
        source_url="https://gta.wiki/w/Vice_City",
        fetched_at="2026-11-29",
    ),
]


@pytest.fixture
def settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma",
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
        chunk_size=200,
        chunk_overlap=40,
        min_score=0.05,
        _env_file=None,
    )


@pytest.fixture
def store(settings):
    return VectorStore(settings, client=chromadb.EphemeralClient())


@pytest.fixture
def pipeline(settings, store):
    return RagPipeline(settings, FakeEmbedder(), FakeChat(), store)
