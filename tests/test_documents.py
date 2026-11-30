import json

import pytest

from app.documents import Document, chunk_document, load_documents


def test_chunks_respect_sections_and_carry_metadata():
    doc = Document(
        doc_id="d1",
        title="Leonida",
        text="# Leonida\n\nIntro text.\n\n## Vice City\n\nNeon streets.\n\n## Keys\n\nIslands.",
        source_url="https://example.org/Leonida",
    )
    chunks = chunk_document(doc, size=500, overlap=50)
    sections = [c.metadata["section"] for c in chunks]
    assert sections == ["Leonida", "Vice City", "Keys"]
    assert all(c.text.startswith("Leonida > ") for c in chunks)
    assert {c.metadata["source_url"] for c in chunks} == {"https://example.org/Leonida"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_long_section_is_windowed_with_overlap():
    body = " ".join(f"Sentence number {i} about Lucia." for i in range(200))
    chunks = chunk_document(Document("d", "T", f"# T\n\n{body}"), size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c.text) < 300 + 40 for c in chunks)  # + "T > T" prefix


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_document(Document("d", "T", "text"), size=100, overlap=100)


def test_content_hash_changes_with_text():
    assert Document("a", "t", "one").content_hash != Document("a", "t", "two").content_hash


def test_load_documents_reads_meta(tmp_path):
    (tmp_path / "x.md").write_text("# X\n\nhello", "utf-8")
    (tmp_path / "x.meta.json").write_text(json.dumps({"title": "X page", "source_url": "u"}), "utf-8")
    (tmp_path / "y.md").write_text("no meta", "utf-8")
    docs = {d.doc_id: d for d in load_documents(tmp_path)}
    assert docs["x"].title == "X page" and docs["x"].source_url == "u"
    assert docs["y"].title == "y"
