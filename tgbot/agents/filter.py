"""Агент-фильтр: запускать ли цикл целиком (есть что ответить или что запомнить) или ждать новых сообщений."""

from __future__ import annotations

from tgbot.agents.common import format_messages_plain
from tgbot.llm import LLM
from tgbot.models import FilterResult, LLMCall, Message

STEP = "filter"

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["pass", "skip"]},
    },
    "required": ["decision"],
    "additionalProperties": False,
}

SYSTEM = """Ты фильтр для чат-бота, который общается в чате друзей как обычный участник. \
Сообщения бота подписаны «Бот».

decision:
- "pass": боту есть что сказать (к нему обратились, спросили его мнение, вопрос повис без ответа, \
можно по-настоящему помочь или пошутить к месту) или в необработанных сообщениях есть то, что стоит \
запомнить надолго (кто есть кто, клички, отношения, учёба и работа, договорённости, даты).
- "skip": повода нет. Друзья часто болтают между собой, без явного повода выбирай "skip"."""

PROMPT = """Текущий разговор (формат «что ответил → кому ответил»):
{messages}

Необработанные сообщения:
{new}"""


async def run_filter(
    llm: LLM,
    model: str,
    messages: list[Message],
    new_ids: set[str],
) -> tuple[FilterResult, LLMCall]:
    prompt = PROMPT.format(
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )
    call = await llm.json(STEP, model, SYSTEM, prompt, SCHEMA, max_tokens=4000)
    d = call.parsed or {}
    decision = "pass" if d.get("decision") == "pass" else "skip"
    result = FilterResult(decision=decision)
    return result, call
