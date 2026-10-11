"""Агент памяти о чате: сокращает текущий разговор и переписывает память о чате.

Запускается только по порогам кратковременной памяти. Память о чате — один текст: агент вписывает в него
срезанные сообщения, обновляет то, что продолжают обсуждать, и выкидывает давно заброшенное.
Проверки new_pinned_id делает ShortTermMemory.apply.
"""

from __future__ import annotations

from datetime import UTC, datetime

from tgbot.agents.common import format_messages_by_day, now_line, s
from tgbot import prompts
from tgbot.llm import LLM
from tgbot.models import LLMCall, MemoryResult, Message

STEP = "chat_memory"

SCHEMA = {
    "type": "object",
    "properties": {"new_pinned_id": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["new_pinned_id", "summary"],
    "additionalProperties": False,
}


async def run_chat_memory(
    llm: LLM,
    model: str,
    summary: str,
    messages: list[Message],
    keep: int,
    max_words: int,
    now: datetime | None = None,
) -> tuple[MemoryResult, LLMCall]:
    now = now or datetime.now(UTC)
    prompt = prompts.render(
        STEP, "prompt",
        now=now_line(now),
        summary=summary or "(пусто)",
        messages=format_messages_by_day(messages),
    )
    system = prompts.render(STEP, "system", keep=keep, words=max_words)
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=8000)
    d = call.parsed or {}
    return MemoryResult(new_pinned_id=s(d.get("new_pinned_id")), summary=s(d.get("summary"))), call
