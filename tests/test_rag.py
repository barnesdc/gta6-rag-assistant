from dataclasses import replace

from app.rag import NO_ANSWER
from tests.conftest import DOCS, FakeChat


def test_ingest_is_incremental(pipeline):
    first = pipeline.ingest(DOCS)
    assert sorted(first.added) == sorted(d.doc_id for d in DOCS)
    calls_after_first = pipeline.embedder.calls

    second = pipeline.ingest(DOCS)
    assert second.added == [] and second.updated == []
    assert sorted(second.unchanged) == sorted(d.doc_id for d in DOCS)
    assert pipeline.embedder.calls == calls_after_first  # nothing re-embedded

    edited = [replace(DOCS[0], text=DOCS[0].text + "\n\n## Update\n\nPatch 1.01 is out."), DOCS[1]]
    third = pipeline.ingest(edited)
    assert third.updated == [DOCS[0].doc_id]
    assert third.unchanged == [DOCS[1].doc_id]


def test_retrieve_finds_relevant_chunk(pipeline):
    pipeline.ingest(DOCS)
    hits = pipeline.retrieve("Which city is Vice City modeled after", k=3)
    assert pipeline.embedder.last_purpose == "query"
    assert hits, "expected at least one hit"
    assert "Miami" in hits[0].text


def test_ask_returns_citations_and_grounds_prompt(pipeline):
    pipeline.ingest(DOCS)
    res = pipeline.ask("Who are the playable protagonists?")
    assert "[1]" in res.answer
    assert res.citations and res.citations[0]["n"] == 1
    # The prompt sent to the model must contain the retrieved context, numbered.
    prompt = pipeline.llm.last_user
    assert "[1] " in prompt and "Question: Who are the playable protagonists?" in prompt


def test_ask_refuses_without_relevant_context(pipeline):
    pipeline.settings.min_score = 0.99  # nothing will clear this bar
    pipeline.ingest(DOCS)
    pipeline.llm = FakeChat(reply="should not be called")
    res = pipeline.ask("What is the airspeed velocity of an unladen swallow?")
    assert res.answer == NO_ANSWER
    assert pipeline.llm.last_user is None  # no tokens spent


def test_only_cited_passages_are_returned_as_citations(pipeline):
    pipeline.ingest(DOCS)
    pipeline.llm = FakeChat(reply="Leonida is based on Florida [2].")
    res = pipeline.ask("What is Leonida based on?", k=3)
    assert [c["n"] for c in res.citations] == [2]
    assert len(res.retrieved) >= 2
