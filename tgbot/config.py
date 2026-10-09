"""Все настраиваемые числа и модели. Значения по умолчанию взяты из docs/spec.md, они стартовые."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


AGENTS = ("filter", "memory", "queries", "responder")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass
class Settings:
    telegram_token: str = ""
    chat_id: int = 0
    data_dir: Path = Path("data")
    timezone: str = "UTC"  # часовой пояс чата: в нём агенты видят время сообщений и «Сейчас»

    # Модель и effort каждого агента. Пустой effort = дефолт модели
    filter_model: str = "claude-haiku-5-5"
    filter_effort: str = "low"
    memory_model: str = "claude-haiku-5-5"
    memory_effort: str = ""
    queries_model: str = "claude-haiku-5-5"
    queries_effort: str = "low"
    responder_model: str = "claude-opus-5-5"
    responder_effort: str = ""
    embeddings: str = "local"  # local | hash
    embeddings_model: str = "intfloat/multilingual-e5-small"

    # Триггеры
    silence_s: float = 30 * 60
    burst_pause_s: float = 17
    burst_n: int = 15

    # Кратковременная память: агент-память запускается, только когда сработал один из порогов
    memory_max_messages: int = 40
    memory_max_tokens: int = 3000
    memory_keep_messages: int = 15  # сколько сообщений агент оставляет в текущем разговоре, не больше
    memory_max_words: int = 300  # длина текста памяти о чате, не больше

    # Долгая память и ответчик
    queries_max: int = 8  # запросов к долгой памяти от агента-запросов, не больше
    search_per_query_k: int = 3  # фактов на один запрос
    search_k: int = 10  # фактов всего, не больше
    # remember_add заменяет старый факт новым только при почти одинаковом тексте. У multilingual-e5 косинусы
    # сжаты: несвязанные факты дают ~0.85, разные похожие («Вова болеет за Спартак» / «Тимур болеет за ЦСКА»)
    # ~0.95, как и настоящий перефраз; при 0.92 бот стирал чужие факты. Исправлять факты — дело remember_update
    duplicate_threshold: float = 0.98

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        env = os.environ
        s.telegram_token = env.get("TELEGRAM_BOT_TOKEN", "")
        s.chat_id = int(env.get("CHAT_ID", "0") or 0)
        s.data_dir = Path(env.get("DATA_DIR", "data"))
        s.timezone = env.get("TIMEZONE", s.timezone).strip() or "UTC"
        try:
            ZoneInfo(s.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"TIMEZONE={s.timezone}: неизвестный часовой пояс, пример: Europe/Chisinau") from None
        for agent in AGENTS:
            for field in ("model", "effort"):
                key = f"{agent}_{field}"
                setattr(s, key, env.get(key.upper(), getattr(s, key)).strip())
            effort = getattr(s, f"{agent}_effort")
            if effort and effort not in EFFORTS:
                raise ValueError(f"{agent.upper()}_EFFORT={effort}: допустимо {', '.join(EFFORTS)} или пусто")
        s.embeddings = env.get("EMBEDDINGS", s.embeddings)
        s.embeddings_model = env.get("EMBEDDINGS_MODEL", s.embeddings_model)
        return s

    def effort_by_step(self) -> dict[str, str]:
        """effort для AnthropicLLM по имени шага (имена шагов совпадают с именами агентов)."""
        return {a: e for a in AGENTS if (e := getattr(self, f"{a}_effort"))}
