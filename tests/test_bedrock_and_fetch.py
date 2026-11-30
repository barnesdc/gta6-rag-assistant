"""Bedrock wrappers and the wiki fetcher, tested with stub clients (no network, no AWS)."""

import io
import json

from app.bedrock import BedrockChat, BedrockEmbedder
from app.config import Settings
from app.fetch import html_to_markdown, slugify
from eval.run_eval import first_supporting_rank


class StubBedrock:
    def __init__(self):
        self.converse_kwargs = None
        self.bodies = []

    def invoke_model(self, modelId, body, **_):
        req = json.loads(body)
        self.bodies.append(req)
        if "nova" in modelId:
            params = req["singleEmbeddingParams"]
            payload = {
                "embeddings": [{"embeddingType": "TEXT", "embedding": [0.2] * params["embeddingDimension"]}]
            }
        else:
            payload = {"embedding": [0.1] * req["dimensions"]}
        return {"body": io.BytesIO(json.dumps(payload).encode())}

    def converse(self, **kwargs):
        self.converse_kwargs = kwargs
        return {
            "output": {"message": {"content": [{"text": "Answer [1]."}]}},
            "usage": {"inputTokens": 42, "outputTokens": 7},
            "stopReason": "end_turn",
        }


def test_titan_embedder_shapes_request():
    stub = StubBedrock()
    vecs = BedrockEmbedder(Settings(_env_file=None), client=stub).embed(["a", "b"])
    assert len(vecs) == 2 and len(vecs[0]) == 1024
    assert stub.bodies[0] == {"inputText": "a", "dimensions": 1024, "normalize": True}


def test_nova_embedder_uses_purpose_and_parses_response():
    s = Settings(_env_file=None, bedrock_embed_model_id="amazon.nova-2-multimodal-embeddings-v1:0")
    stub = StubBedrock()
    emb = BedrockEmbedder(s, client=stub)
    assert len(emb.embed(["doc text"], purpose="index")[0]) == 1024
    emb.embed(["a question"], purpose="query")
    purposes = [b["singleEmbeddingParams"]["embeddingPurpose"] for b in stub.bodies]
    assert purposes == ["GENERIC_INDEX", "GENERIC_RETRIEVAL"]
    assert stub.bodies[1]["singleEmbeddingParams"]["text"]["value"] == "a question"


def test_bedrock_chat_uses_converse_and_guardrail():
    stub = StubBedrock()
    s = Settings(_env_file=None, bedrock_guardrail_id="gr-123")
    out = BedrockChat(s, client=stub).generate("sys", "user q")
    assert out["text"] == "Answer [1]." and out["usage"]["outputTokens"] == 7
    assert stub.converse_kwargs["modelId"].startswith("us.anthropic.claude")
    assert stub.converse_kwargs["guardrailConfig"]["guardrailIdentifier"] == "gr-123"


def test_html_to_markdown_strips_wiki_chrome():
    html = """
    <div><table class="infobox"><tr><td>junk</td></tr></table>
    <p>Lucia Caminos is a protagonist.<sup class="reference">[1]</sup></p>
    <h2>Biography</h2><p>Born in Liberty City.</p><ul><li>Fighter</li></ul>
    <h2>References</h2><p>Should be dropped.</p></div>
    """
    md = html_to_markdown(html)
    assert "junk" not in md and "[1]" not in md
    assert "## Biography" in md and "- Fighter" in md
    assert "Should be dropped" not in md


def test_slugify():
    assert slugify("Vice City (HD Universe)") == "vice_city_hd_universe"


def test_eval_rank():
    assert first_supporting_rank(["nothing", "Jason and Lucia"], ["jason", "lucia"]) == 2
    assert first_supporting_rank(["nothing"], ["x"]) is None
