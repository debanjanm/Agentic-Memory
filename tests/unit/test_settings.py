"""Settings: env loading, alias fallbacks, masked secrets, repo-root .env path."""

import pytest

from ai.config.settings import ENV_FILE, PROJECT_ROOT, Settings

_VARS = (
    "LLM_MODEL",
    "OPENROUTER_MODEL",
    "OPENROUTER_API_KEY",
    "NEO4J_AUTH_USER",
    "NEO4J_USERNAME",
    "NEO4J_DATABASE",
    "NEO4J_PASSWORD",
)


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for key in _VARS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_env_file_is_at_repo_root() -> None:
    assert ENV_FILE == PROJECT_ROOT / ".env"
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_openrouter_model_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _settings(monkeypatch, OPENROUTER_MODEL="a/b").llm_model == "a/b"
    assert _settings(monkeypatch, OPENROUTER_MODEL="a/b", LLM_MODEL="c/d").llm_model == "c/d"


def test_neo4j_user_and_database_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch)
    assert (s.neo4j_user, s.neo4j_database) == ("neo4j", "neo4j")
    s = _settings(monkeypatch, NEO4J_USERNAME="abc123")
    assert (s.neo4j_user, s.neo4j_database) == ("abc123", "abc123")
    s = _settings(monkeypatch, NEO4J_AUTH_USER="u", NEO4J_USERNAME="x", NEO4J_DATABASE="db")
    assert (s.neo4j_user, s.neo4j_database) == ("u", "db")


def test_secrets_are_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _settings(monkeypatch, OPENROUTER_API_KEY="sk-live", NEO4J_PASSWORD="pw-live")
    assert s.openrouter_api_key.get_secret_value() == "sk-live"
    assert "sk-live" not in repr(s) and "pw-live" not in repr(s)
