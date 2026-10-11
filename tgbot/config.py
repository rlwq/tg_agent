"""Все настраиваемые числа и модели. Значения по умолчанию взяты из docs/spec.md, они стартовые."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


AGENTS = ("vision", "filter", "chat_memory", "associations", "chronicler", "responder")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


ENV_DIR = Path("env")
# ключи и токены; чат, админ, часовой пояс; модели. Вкладки панели пишут в telegram.env и models.env
SECRETS_ENV, TELEGRAM_ENV, MODELS_ENV = "secrets.env", "telegram.env", "models.env"


def load_env(env_dir: Path = ENV_DIR) -> list[Path]:
    """Загружает настройки из env/secrets.env, env/telegram.env, env/models.env (переменные окружения машины
    важнее файлов). Если папки env/ нет, читает старый единый .env. Возвращает прочитанные файлы."""
    from dotenv import load_dotenv

    files = [p for p in (env_dir / n for n in (SECRETS_ENV, TELEGRAM_ENV, MODELS_ENV)) if p.exists()]
    if not files and Path(".env").exists():
        files = [Path(".env")]
    for p in files:
        load_dotenv(p)
    return files


def write_env(path: Path, values: dict[str, object]) -> None:
    """Строки `КЛЮЧ=…` в .env заменяются, недостающие дописываются в конец. Остальные строки (токены, ключи,
    комментарии) не трогаются."""
    values = {k: str(v) for k, v in values.items()}
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if key in values:
            lines[i] = f"{key}={values.pop(key)}"
    lines += [f"{k}={v}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass
class Settings:
    telegram_token: str = ""
    chat_id: int = 0
    admin_id: int = 0  # Telegram id того, кому можно команду /name; 0 = никому
    data_dir: Path = Path("data")
    timezone: str = "UTC"  # часовой пояс чата: в нём агенты видят время сообщений и «Сейчас»

    # Модель и effort каждого агента. Пустой effort = дефолт модели
    vision_model: str = "claude-haiku-5-5"
    vision_effort: str = "low"
    filter_model: str = "claude-haiku-5-5"
    filter_effort: str = "low"
    chat_memory_model: str = "claude-haiku-5-5"
    chat_memory_effort: str = ""
    associations_model: str = "claude-haiku-5-5"
    associations_effort: str = "low"
    chronicler_model: str = "claude-haiku-5-5"
    chronicler_effort: str = ""
    responder_model: str = "claude-opus-5-5"
    responder_effort: str = ""
    embeddings: str = "local"  # local | hash
    embeddings_model: str = "intfloat/multilingual-e5-small"

    # Триггеры
    silence_s: float = 30 * 60
    burst_pause_s: float = 17
    burst_n: int = 15

    # Кратковременная память: агент памяти о чате запускается, только когда сработал один из порогов
    memory_max_messages: int = 40
    memory_max_tokens: int = 3000
    memory_keep_messages: int = 15  # сколько сообщений агент оставляет в текущем разговоре, не больше
    memory_max_words: int = 300  # длина текста памяти о чате, не больше

    # Память о мире и ответчик
    search_per_query_k: int = 10  # фактов на один запрос
    search_k: int = 200  # фактов всего за цикл: страховка, а не рабочий лимит — запросы не должны его выбирать
    # add летописца заменяет старый факт новым только при почти одинаковом тексте. У multilingual-e5 косинусы
    # сжаты: несвязанные факты дают ~0.85, разные похожие («Вова болеет за Спартак» / «Тимур болеет за ЦСКА»)
    # ~0.95, как и настоящий перефраз; при 0.92 бот стирал чужие факты. Исправлять факты — дело update летописца
    duplicate_threshold: float = 0.98

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        env = os.environ
        s.telegram_token = env.get("TELEGRAM_BOT_TOKEN", "")
        s.chat_id = int(env.get("CHAT_ID", "0") or 0)
        s.admin_id = int(env.get("ADMIN_ID", "0") or 0)
        s.data_dir = Path(env.get("DATA_DIR", "data"))
        s.timezone = env.get("TIMEZONE", s.timezone).strip() or "UTC"
        try:
            ZoneInfo(s.timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"TIMEZONE={s.timezone}: неизвестный часовой пояс, пример: Europe/Chisinau") from None
        for agent in AGENTS:
            for field in ("model", "effort"):
                key = f"{agent}_{field}"
                old = {"associations": "QUERIES", "chat_memory": "MEMORY"}.get(agent)  # прежние имена агентов
                old = f"{old}_{field}".upper() if old else None
                value = env.get(key.upper(), env.get(old, getattr(s, key)) if old else getattr(s, key))
                setattr(s, key, value.strip())
            effort = getattr(s, f"{agent}_effort")
            if effort and effort not in EFFORTS:
                raise ValueError(f"{agent.upper()}_EFFORT={effort}: допустимо {', '.join(EFFORTS)} или пусто")
        s.embeddings = env.get("EMBEDDINGS", s.embeddings)
        s.embeddings_model = env.get("EMBEDDINGS_MODEL", s.embeddings_model)
        return s

    def save_env(self, path: Path, agents: tuple[str, ...] = AGENTS) -> None:
        """Пишет модель и effort агентов в .env (см. write_env)."""
        write_env(path, {f"{a}_{f}".upper(): getattr(self, f"{a}_{f}") for a in agents for f in ("model", "effort")})

    def effort_by_step(self) -> dict[str, str]:
        """effort для AnthropicLLM по имени шага (имена шагов совпадают с именами агентов)."""
        return {a: e for a in AGENTS if (e := getattr(self, f"{a}_effort"))}
