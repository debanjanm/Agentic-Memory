"""Typed, env-driven settings (pydantic-settings).

Values come from real environment variables first, then the repo-root ``.env``
file, then the defaults below. Read config through :func:`get_settings`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Paths ────────────────────────────────────────────────────────────────────

# ai/config/settings.py -> repo root, so .env is found whatever the working directory is.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"

_DEFAULT_LLM_MODEL = "anthropic/claude-3-5-sonnet"

# ── Settings ─────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    """Application settings; field names map to upper-case env vars (``llm_model`` -> ``LLM_MODEL``)."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # OpenRouter
    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = _DEFAULT_LLM_MODEL
    openrouter_model: str | None = None  # alias env var for llm_model
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_dimensions: int = 1536

    # ChromaDB
    chroma_persist_path: str = "./data/chroma"
    chroma_collection: str = "memories"

    # Neo4j AuraDB. AuraDB exports NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD / NEO4J_DATABASE;
    # username and database vary per instance, so take them from the AuraDB console.
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_auth_user: str = ""  # NEO4J_AUTH_USER, wins over NEO4J_USERNAME
    neo4j_username: str = ""  # NEO4J_USERNAME (AuraDB export)
    neo4j_password: SecretStr = SecretStr("")
    neo4j_database: str = ""

    # FastAPI
    api_host: str = "0.0.0.0"  # noqa: S104 - bind-all is intended inside the container
    api_port: int = 8000
    api_secret_key: SecretStr = SecretStr("change-me")
    api_key_auth_enabled: bool = False
    api_key: SecretStr = SecretStr("")

    @model_validator(mode="after")
    def resolve_aliases(self) -> Settings:
        """Apply the OpenRouter-model and Neo4j user/database fallback chains."""
        # OPENROUTER_MODEL -> llm_model, unless LLM_MODEL was set explicitly.
        if self.openrouter_model and self.llm_model == _DEFAULT_LLM_MODEL:
            self.llm_model = self.openrouter_model
        # NEO4J_AUTH_USER -> NEO4J_USERNAME -> "neo4j"
        if not self.neo4j_auth_user:
            self.neo4j_auth_user = self.neo4j_username or "neo4j"
        # Database name falls back to the user name (AuraDB pattern).
        if not self.neo4j_database:
            self.neo4j_database = self.neo4j_auth_user
        return self

    @property
    def neo4j_user(self) -> str:
        """Convenience alias used by the Neo4j client."""
        return self.neo4j_auth_user


# ── Accessor ─────────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
