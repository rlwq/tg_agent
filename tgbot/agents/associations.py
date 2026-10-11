"""Агент-ассоциаций: по переписке составляет короткие запросы к памяти о мире.

Запрос на всё, что называет человека, вещь или явление (имена, клички, местные словечки), и на отсылки
(«у меня в унике» от Тимура → «университет, в котором учится Тимур»). Поиск идёт по каждому запросу отдельно.
"""

from __future__ import annotations

from tgbot.agents.common import format_messages_plain, s
from tgbot import prompts
from tgbot.llm import LLM
from tgbot.models import LLMCall, Message

STEP = "associations"

SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


async def run_associations(
    llm: LLM, model: str, messages: list[Message], new_ids: set[str], summary: str = ""
) -> tuple[list[str], LLMCall]:
    """summary — память о чате: по ней раскрываются отсылки к тому, о чём говорили раньше."""
    prompt = prompts.render(
        STEP, "prompt",
        summary=summary or "(пусто)",
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )
    system = prompts.text(STEP, "system")
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=4000)
    queries: list[str] = []
    for q in (call.parsed or {}).get("queries") or []:
        q = s(q) if isinstance(q, str) else ""
        if q and q not in queries:
            queries.append(q)
    return queries, call
