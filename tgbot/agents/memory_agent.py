"""Агент-память: сдвигает закреплённое вперёд и сворачивает срезанные сообщения в сводку.

Проверки new_pinned_id (существует, только вперёд, не позже свежей цепочки) делает ShortTermMemory.apply.
"""

from __future__ import annotations

from tgbot.agents.common import format_messages, format_topics, s
from tgbot.llm import LLM
from tgbot.models import LLMCall, MemoryResult, Message, Topic

STEP = "memory"

TOPIC_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "who_said_what": {"type": "string"},
        "from_ts": {"type": "string"},
        "to_ts": {"type": "string"},
    },
    "required": ["title", "who_said_what", "from_ts", "to_ts"],
    "additionalProperties": False,
}

SCHEMA = {
    "type": "object",
    "properties": {
        "new_pinned_id": {"type": "string"},
        "summary": {"type": "array", "items": TOPIC_SCHEMA},
    },
    "required": ["new_pinned_id", "summary"],
    "additionalProperties": False,
}

SYSTEM = """Ты ведёшь кратковременную память бота «{bot}» в чате друзей. Работаешь как память человека \
в разговоре: перед глазами немного свежих сообщений (около 20–30), зато сводка по всему диалогу глубокая \
и подробная.

Тебе дают сводку прошлых тем и текущий разговор: сообщения от закреплённого (самого старого) до последнего.

Сделай две вещи:
1. new_pinned_id: id сообщения, с которого начнётся текущий разговор. Всё, что раньше, уходит в сводку. \
Двигай смело: оставь перед глазами только то, что относится к текущей теме, примерно последние 20–30 сообщений \
или меньше, если тема сменилась. Можно только вперёд: id должен быть из списка. Если сдвигать нечего, верни \
id первого сообщения. Последние сообщения (свежая цепочка) всегда остаются в текущем разговоре.
2. summary: ПОЛНАЯ новая сводка = все старые темы (не теряй их, можно дополнять) + срезанные сообщения, \
свёрнутые в темы. Для каждой темы: title (коротко), who_said_what (кто что сказал и решил, с именами, \
подробно: цифры, даты, договорённости, мнения), from_ts и to_ts (время первого и последнего сообщения \
темы в формате «ДД.ММ ЧЧ:ММ»). Важные факты из срезанного сохраняй, даже если тема уже сменилась. \
Порядок тем хронологический.

Ответ строго JSON по схеме."""

PROMPT = """Сводка прошлых тем:
{topics}

Текущий разговор (формат «[id] дата время автор → [ответ на id]: текст»):
{messages}"""


async def run_memory_agent(
    llm: LLM, model: str, summary: list[Topic], messages: list[Message], bot_name: str
) -> tuple[MemoryResult, LLMCall]:
    system = SYSTEM.format(bot=bot_name)
    prompt = PROMPT.format(topics=format_topics(summary), messages=format_messages(messages, with_date=True))
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=8000)
    d = call.parsed or {}
    topics = []
    for t in d.get("summary") or []:
        if not isinstance(t, dict) or not s(t.get("title")):
            continue
        topics.append(
            Topic(
                title=s(t.get("title")),
                who_said_what=s(t.get("who_said_what")),
                from_ts=s(t.get("from_ts")),
                to_ts=s(t.get("to_ts")),
            )
        )
    return MemoryResult(new_pinned_id=s(d.get("new_pinned_id")), summary=topics), call
