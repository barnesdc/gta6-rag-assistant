from fastapi.testclient import TestClient

from app.main import app, get_pipeline
from tests.conftest import DOCS


def _client(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    return TestClient(app)


def test_health_and_sources(pipeline):
    pipeline.ingest(DOCS)
    c = _client(pipeline)
    assert c.get("/health").json()["chunks_indexed"] > 0
    titles = {s["title"] for s in c.get("/sources").json()}
    assert "Vice City (GTA Wiki)" in titles


def test_ask_endpoint(pipeline):
    pipeline.ingest(DOCS)
    r = _client(pipeline).post("/ask", json={"question": "Who are the protagonists?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] and body["citations"][0]["source_url"].startswith("https://")


def test_ask_validates_input(pipeline):
    pipeline.ingest(DOCS)
    assert _client(pipeline).post("/ask", json={"question": "?"}).status_code == 422


def test_ask_on_empty_index_is_503(pipeline):
    assert _client(pipeline).post("/ask", json={"question": "Who is Lucia?"}).status_code == 503


def test_index_page_served(pipeline):
    r = _client(pipeline).get("/")
    assert r.status_code == 200 and "GTA 6 RAG Assistant" in r.text
