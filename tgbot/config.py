"""Все настраиваемые числа и модели. Значения по умолчанию взяты из docs/spec.md, они стартовые."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    telegram_token: str = ""
    chat_id: int = 0
    data_dir: Path = Path("data")

    # Модели
    responder_model: str = "claude-opus-5-5"
    cheap_model: str = "claude-haiku-5-5"
    embeddings: str = "local"  # local | hash
    embeddings_model: str = "intfloat/multilingual-e5-small"

    # Триггеры
    silence_s: float = 30 * 60
    burst_pause_s: float = 17
    burst_n: int = 15

    # Кратковременная память
    safety_max_messages: int = 40
    safety_max_tokens: int = 3000
    safety_long_pause_s: float = 2 * 60 * 60

    # Долгая память и ответчик
    search_k: int = 10
    recent_for_responder: int = 5
    duplicate_threshold: float = 0.92

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        env = os.environ
        s.telegram_token = env.get("TELEGRAM_BOT_TOKEN", "")
        s.chat_id = int(env.get("CHAT_ID", "0") or 0)
        s.data_dir = Path(env.get("DATA_DIR", "data"))
        s.responder_model = env.get("RESPONDER_MODEL", s.responder_model)
        s.cheap_model = env.get("CHEAP_MODEL", s.cheap_model)
        s.embeddings = env.get("EMBEDDINGS", s.embeddings)
        s.embeddings_model = env.get("EMBEDDINGS_MODEL", s.embeddings_model)
        return s
