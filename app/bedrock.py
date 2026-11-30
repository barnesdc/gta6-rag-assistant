"""Thin wrappers around Amazon Bedrock: text embeddings (Titan or Nova) and the Converse API for chat.

Both classes take an optional boto3 client so tests can inject a fake one.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

import boto3
from botocore.config import Config

from app.config import Settings

log = logging.getLogger(__name__)

# Retries with exponential backoff for throttling (Well-Architected: Reliability pillar).
_BOTO_CONFIG = Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=60)


class Embedder(Protocol):
    def embed(self, texts: list[str], purpose: str = "index") -> list[list[float]]: ...


class ChatModel(Protocol):
    def generate(self, system: str, user: str) -> dict: ...


def runtime_client(settings: Settings):
    return boto3.client("bedrock-runtime", region_name=settings.aws_region, config=_BOTO_CONFIG)


class BedrockEmbedder:
    """Bedrock text embeddings. Supports two model families, picked from the model id:

    - amazon.titan-embed-text-v2:0            (Titan Text Embeddings V2, default)
    - amazon.nova-2-multimodal-embeddings-v1:0 (Nova Multimodal Embeddings, newer)

    `purpose` is "index" for documents and "query" for questions. Nova uses it to optimise
    the vector for each side of retrieval; Titan ignores it.
    """

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self.client = client or runtime_client(settings)
        self.model_id = settings.bedrock_embed_model_id
        self.family = "nova" if "nova" in self.model_id else "titan"

    def _body(self, text: str, purpose: str) -> str:
        if self.family == "nova":
            return json.dumps(
                {
                    "taskType": "SINGLE_EMBEDDING",
                    "singleEmbeddingParams": {
                        "embeddingPurpose": "GENERIC_RETRIEVAL" if purpose == "query" else "GENERIC_INDEX",
                        "embeddingDimension": self.settings.embed_dimensions,  # 256, 384, 1024 or 3072
                        "text": {"truncationMode": "END", "value": text},
                    },
                }
            )
        return json.dumps(
            {
                "inputText": text[:8000],  # stay well under Titan's input limit
                "dimensions": self.settings.embed_dimensions,  # 256, 512 or 1024
                "normalize": True,
            }
        )

    def _parse(self, payload: dict) -> list[float]:
        if self.family == "nova":
            return payload["embeddings"][0]["embedding"]
        return payload["embedding"]

    def embed(self, texts: list[str], purpose: str = "index") -> list[list[float]]:
        vectors = []
        for text in texts:  # both APIs take one text per synchronous request
            resp = self.client.invoke_model(
                modelId=self.model_id,
                body=self._body(text, purpose),
                contentType="application/json",
                accept="application/json",
            )
            vectors.append(self._parse(json.loads(resp["body"].read())))
        return vectors


# Backwards-compatible name
TitanEmbedder = BedrockEmbedder


class BedrockChat:
    """Claude (or any Bedrock chat model) through the model-agnostic Converse API."""

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self.client = client or runtime_client(settings)

    def generate(self, system: str, user: str) -> dict:
        kwargs = {
            "modelId": self.settings.bedrock_llm_model_id,
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {
                "maxTokens": self.settings.max_tokens,
                "temperature": self.settings.temperature,
            },
        }
        if self.settings.bedrock_guardrail_id:
            kwargs["guardrailConfig"] = {
                "guardrailIdentifier": self.settings.bedrock_guardrail_id,
                "guardrailVersion": self.settings.bedrock_guardrail_version,
            }
        resp = self.client.converse(**kwargs)
        text = "".join(block.get("text", "") for block in resp["output"]["message"]["content"])
        usage = resp.get("usage", {})
        log.info(
            "bedrock.converse model=%s in=%s out=%s stop=%s",
            self.settings.bedrock_llm_model_id,
            usage.get("inputTokens"),
            usage.get("outputTokens"),
            resp.get("stopReason"),
        )
        return {"text": text, "usage": usage, "stop_reason": resp.get("stopReason")}
