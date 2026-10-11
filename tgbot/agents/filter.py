"""Агент-фильтр: запускать ли цикл целиком (есть что ответить или что запомнить) или ждать новых сообщений."""

from __future__ import annotations

from tgbot.agents.common import format_messages_plain
from tgbot import prompts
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


async def run_filter(
    llm: LLM,
    model: str,
    messages: list[Message],
    new_ids: set[str],
) -> tuple[FilterResult, LLMCall]:
    prompt = prompts.render(
        STEP, "prompt",
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )
    call = await llm.json(STEP, model, prompts.text(STEP, "system"), prompt, SCHEMA, max_tokens=4000)
    d = call.parsed or {}
    decision = "pass" if d.get("decision") == "pass" else "skip"
    result = FilterResult(decision=decision)
    return result, call
