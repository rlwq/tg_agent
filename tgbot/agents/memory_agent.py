"""Агент-память: сокращает текущий разговор и переписывает память о чате.

Запускается только по порогам кратковременной памяти. Память о чате — один текст: агент вписывает в него
срезанные сообщения, обновляет то, что продолжают обсуждать, и выкидывает давно заброшенное.
Проверки new_pinned_id делает ShortTermMemory.apply.
"""

from __future__ import annotations

from datetime import UTC, datetime

from tgbot.agents.common import format_messages_by_day, now_line, s
from tgbot.llm import LLM
from tgbot.models import LLMCall, MemoryResult, Message

STEP = "memory"

SCHEMA = {
    "type": "object",
    "properties": {"new_pinned_id": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["new_pinned_id", "summary"],
    "additionalProperties": False,
}

SYSTEM = """Ты ведёшь память о чате друзей: связный текст о том, что сейчас происходит в чате. \
Текущий разговор разросся, его надо сократить.

Верни:
- new_pinned_id: id сообщения, с которого начнётся текущий разговор. Оставь только последнюю тему, \
не больше {keep} сообщений. Всё, что раньше, перенеси в память.
- summary: новый текст памяти, не больше {words} слов. Впиши в него срезанные сообщения: кто что сказал \
и о чём договорились, с именами. Что продолжают обсуждать, обнови и держи подробно. Что давно \
не обсуждали, сокращай, а совсем старое выкидывай. У каждой темы указывай, когда её обсуждали \
в последний раз: день и время, например «8 окт 15:32». Относительные даты («завтра», «в субботу») \
пересчитывай от «Сейчас» в день и месяц."""

PROMPT = """Сейчас: {now}

Память:
{summary}

Текущий разговор (формат «[id] время автор → [ответ на id]: текст»):
{messages}"""


async def run_memory_agent(
    llm: LLM,
    model: str,
    summary: str,
    messages: list[Message],
    keep: int,
    max_words: int,
    now: datetime | None = None,
) -> tuple[MemoryResult, LLMCall]:
    now = now or datetime.now(UTC)
    prompt = PROMPT.format(
        now=now_line(now),
        summary=summary or "(пусто)",
        messages=format_messages_by_day(messages),
    )
    system = SYSTEM.format(keep=keep, words=max_words)
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=8000)
    d = call.parsed or {}
    return MemoryResult(new_pinned_id=s(d.get("new_pinned_id")), summary=s(d.get("summary"))), call
