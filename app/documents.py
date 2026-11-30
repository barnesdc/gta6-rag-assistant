"""Loading raw documents from disk and splitting them into retrievable chunks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source_url: str = ""
    fetched_at: str = ""
    license: str = ""

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


def load_documents(raw_dir: Path) -> list[Document]:
    """Load every `*.md` file in raw_dir. Metadata lives in a sibling `*.meta.json` file."""
    docs: list[Document] = []
    for path in sorted(raw_dir.glob("*.md")):
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        docs.append(
            Document(
                doc_id=path.stem,
                title=meta.get("title", path.stem.replace("_", " ")),
                text=path.read_text("utf-8"),
                source_url=meta.get("source_url", ""),
                fetched_at=meta.get("fetched_at", ""),
                license=meta.get("license", ""),
            )
        )
    return docs


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (section_heading, section_body) pairs."""
    sections: list[tuple[str, str]] = []
    current_heading, buf = "Overview", []
    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            if "".join(buf).strip():
                sections.append((current_heading, "\n".join(buf).strip()))
            current_heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current_heading, "\n".join(buf).strip()))
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    """Split long text into overlapping windows, preferring paragraph/sentence boundaries."""
    if len(text) <= size:
        return [text]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # back off to the nearest paragraph or sentence break inside the window
            cut = max(text.rfind("\n\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def chunk_document(doc: Document, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    """Section-aware chunking: each chunk stays inside one heading and carries it as context."""
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks: list[Chunk] = []
    for section, body in _split_sections(doc.text):
        for i, piece in enumerate(_window(body, size, overlap)):
            n = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{n}",
                    doc_id=doc.doc_id,
                    # Prefix with title + section so the embedding knows what the chunk is about.
                    text=f"{doc.title} > {section}\n\n{piece}",
                    metadata={
                        "doc_id": doc.doc_id,
                        "title": doc.title,
                        "section": section,
                        "part": i,
                        "source_url": doc.source_url,
                        "fetched_at": doc.fetched_at,
                        "content_hash": doc.content_hash,
                    },
                )
            )
    return chunks
