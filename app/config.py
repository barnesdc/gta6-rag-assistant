"""Runtime settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # AWS / Bedrock
    aws_region: str = "us-east-1"
    # Cross-region inference profile for Claude Haiku 4.5 (cheap + fast). Swap for Sonnet if you want.
    bedrock_llm_model_id: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    # Titan Text Embeddings V2, or "amazon.nova-2-multimodal-embeddings-v1:0" for Nova embeddings
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"
    embed_dimensions: int = 1024
    # Optional Bedrock Guardrail (create one in the console, paste its id/version here)
    bedrock_guardrail_id: str | None = None
    bedrock_guardrail_version: str = "DRAFT"

    # Retrieval
    chunk_size: int = 1200
    chunk_overlap: int = 200
    top_k: int = 5
    min_score: float = 0.25  # cosine similarity floor; below this we say "I don't know"

    # Storage
    data_dir: Path = Path("data")
    chroma_dir: Path = Path(".chroma")
    collection_name: str = "gta6"

    # LLM generation
    max_tokens: int = 700
    temperature: float = 0.2

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"


@lru_cache
def get_settings() -> Settings:
    return Settings()
