"""Агент-ассоциаций: по переписке составляет короткие запросы к памяти о мире.

Ищет имена, слова не в прямом смысле (клички, местные словечки) и неявные отсылки
(«у меня в унике» от Тимура → «университет, в котором учится Тимур»). Поиск идёт по каждому запросу отдельно.
"""

from __future__ import annotations

from tgbot.agents.common import format_messages_plain, s
from tgbot.llm import LLM
from tgbot.models import LLMCall, Message

STEP = "associations"

SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}

SYSTEM = """Ты составляешь запросы к памяти о мире чат-бота, который общается в чате друзей. \
В памяти лежат короткие факты о людях, например «Игнат учится в НГУ», «У Ефима кличка Пончик». \
Сообщения бота подписаны «Бот». Имена в примерах выдуманные, таких людей в чате нет.

По переписке, прежде всего по необработанным сообщениям, составь до {limit} запросов, по которым стоит \
поискать факты:
- люди, о которых говорят;
- слова не в прямом смысле: клички, прозвища, местные словечки;
- неявные отсылки: «у меня в унике» от Игната → «университет, в котором учится Игнат».
Каждый запрос — короткая фраза, понятная без переписки: полные имена, без «я», «он», «там»."""

PROMPT = """Текущий разговор (формат «что ответил → кому ответил»):
{messages}

Необработанные сообщения:
{new}"""


async def run_associations(
    llm: LLM, model: str, messages: list[Message], new_ids: set[str], limit: int
) -> tuple[list[str], LLMCall]:
    prompt = PROMPT.format(
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )
    call = await llm.json(STEP, model, SYSTEM.format(limit=limit), prompt, SCHEMA, max_tokens=4000)
    queries: list[str] = []
    for q in (call.parsed or {}).get("queries") or []:
        q = s(q) if isinstance(q, str) else ""
        if q and q not in queries:
            queries.append(q)
    return queries[:limit], call
