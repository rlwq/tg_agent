"""Настройки из переменных окружения."""

from pathlib import Path

import pytest

from tgbot.config import AGENTS, Settings

ENV_KEYS = [
    "TELEGRAM_BOT_TOKEN", "CHAT_ID", "DATA_DIR", "TIMEZONE", "EMBEDDINGS", "EMBEDDINGS_MODEL",
    *[f"{a.upper()}_{f}" for a in AGENTS for f in ("MODEL", "EFFORT")],
]


@pytest.fixture
def env(monkeypatch):
    """Чистое окружение: настоящий .env/переменные машины не влияют на тест."""
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_agents():
    assert AGENTS == ("vision", "filter", "chat_memory", "associations", "chronicler", "responder")


def test_defaults(env):
    s = Settings.from_env()
    assert s.telegram_token == "" and s.chat_id == 0 and s.data_dir == Path("data")
    assert s.timezone == "UTC"
    assert s.vision_model == "claude-haiku-5-5" and s.vision_effort == "low"
    assert s.filter_model == "claude-haiku-5-5" and s.filter_effort == "low"
    assert s.chat_memory_model == "claude-haiku-5-5" and s.chat_memory_effort == ""
    assert s.associations_model == "claude-haiku-5-5" and s.associations_effort == "low"
    assert s.chronicler_model == "claude-haiku-5-5" and s.chronicler_effort == ""
    assert s.responder_model == "claude-opus-5-5" and s.responder_effort == ""
    assert s.effort_by_step() == {"vision": "low", "filter": "low", "associations": "low"}
    assert (s.memory_max_messages, s.memory_max_tokens, s.memory_keep_messages, s.memory_max_words) == (40, 3000, 15, 300)
    assert (s.search_per_query_k, s.search_k) == (10, 200) and not hasattr(s, "queries_max")
    for gone in ("cheap_model", "recent_for_responder", "safety_max_messages", "safety_max_tokens"):
        assert not hasattr(s, gone)


def test_from_env(env):
    env.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    env.setenv("CHAT_ID", "-100500")
    env.setenv("DATA_DIR", "/tmp/бот")
    env.setenv("TIMEZONE", " Europe/Chisinau ")
    env.setenv("RESPONDER_MODEL", " claude-sonnet-5-5 ")
    env.setenv("RESPONDER_EFFORT", "high")
    env.setenv("FILTER_EFFORT", "")  # пусто = дефолт модели
    env.setenv("CHAT_MEMORY_MODEL", "claude-opus-5-5")
    env.setenv("ASSOCIATIONS_EFFORT", "medium")
    env.setenv("EMBEDDINGS", "hash")
    s = Settings.from_env()
    assert s.telegram_token == "123:abc" and s.chat_id == -100500 and s.data_dir == Path("/tmp/бот")
    assert s.timezone == "Europe/Chisinau"
    assert s.responder_model == "claude-sonnet-5-5" and s.responder_effort == "high"
    assert s.filter_effort == "" and s.chat_memory_model == "claude-opus-5-5"
    assert s.embeddings == "hash"
    assert s.effort_by_step() == {"vision": "low", "associations": "medium", "responder": "high"}


def test_empty_values(env):
    env.setenv("CHAT_ID", "")
    env.setenv("TIMEZONE", "  ")
    s = Settings.from_env()
    assert s.chat_id == 0 and s.timezone == "UTC"


def test_invalid_effort(env):
    env.setenv("CHAT_MEMORY_EFFORT", "ultra")
    with pytest.raises(ValueError, match="CHAT_MEMORY_EFFORT=ultra"):
        Settings.from_env()


def test_invalid_timezone(env):
    env.setenv("TIMEZONE", "Europe/Atlantis")
    with pytest.raises(ValueError, match="TIMEZONE=Europe/Atlantis"):
        Settings.from_env()
    env.setenv("TIMEZONE", "../etc/passwd")
    with pytest.raises(ValueError, match="TIMEZONE"):
        Settings.from_env()


def test_load_env_reads_three_files(tmp_path, env, monkeypatch):
    from tgbot.config import load_env

    d = tmp_path / "env"
    d.mkdir()
    (d / "secrets.env").write_text("TELEGRAM_BOT_TOKEN=123:abc\n", encoding="utf-8")
    (d / "telegram.env").write_text("CHAT_ID=-100500\nADMIN_ID=7\n", encoding="utf-8")
    (d / "models.env").write_text("RESPONDER_MODEL=claude-sonnet-5-5\n", encoding="utf-8")
    monkeypatch.delenv("ADMIN_ID", raising=False)
    monkeypatch.chdir(tmp_path)
    assert [p.name for p in load_env(d)] == ["secrets.env", "telegram.env", "models.env"]
    s = Settings.from_env()
    assert (s.telegram_token, s.chat_id, s.admin_id, s.responder_model) == ("123:abc", -100500, 7, "claude-sonnet-5-5")
