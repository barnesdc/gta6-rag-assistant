"""Thin wrappers around Amazon Bedrock: Titan embeddings and the Converse API for chat.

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
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class ChatModel(Protocol):
    def generate(self, system: str, user: str) -> dict: ...


def runtime_client(settings: Settings):
    return boto3.client("bedrock-runtime", region_name=settings.aws_region, config=_BOTO_CONFIG)


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2. One text per request (that's how the API works)."""

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self.client = client or runtime_client(settings)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            body = json.dumps(
                {
                    "inputText": text[:8000],  # stay well under Titan's input limit
                    "dimensions": self.settings.embed_dimensions,
                    "normalize": True,
                }
            )
            resp = self.client.invoke_model(
                modelId=self.settings.bedrock_embed_model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            vectors.append(json.loads(resp["body"].read())["embedding"])
        return vectors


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
