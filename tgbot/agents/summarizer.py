"""Агент-саммарайзер: компактный контекст для ответчика."""

from __future__ import annotations

from tgbot.agents.common import format_messages, format_topics, s
from tgbot.llm import LLM
from tgbot.models import Fact, LLMCall, Message, SummaryResult, Topic

STEP = "summarizer"

SCHEMA = {
    "type": "object",
    "properties": {
        "situation": {"type": "string"},
        "relevant_topics": {"type": "array", "items": {"type": "string"}},
        "relevant_facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        },
        "key_messages": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["situation", "relevant_topics", "relevant_facts", "key_messages"],
    "additionalProperties": False,
}

SYSTEM = """Ты готовишь контекст для бота «{bot}», который участвует в чате друзей как обычный участник. \
Бот сам решит, что делать; твоя задача собрать для него только нужное.

Верни:
- situation: 2–3 предложения, о чём сейчас разговор и что произошло, с именами.
- relevant_topics: названия тем из сводки, связанные с текущим разговором (дословно как в сводке).
- relevant_facts: факты из долгой памяти, которые пригодятся для ответа или которые, возможно, надо \
исправить. Только из списка найденных, дословно и с их исходными id. Своих фактов не придумывай.
- key_messages: id сообщений из текущего разговора, на которые стоит ответить или которые стоит запомнить. \
Только реальные id из списка. Последние 5 сообщений бот и так увидит, их можно не повторять.

Ответ строго JSON по схеме."""

PROMPT = """Почему фильтр решил, что боту есть что сказать: {reason}

Сводка прошлых тем:
{topics}

Найденные факты долгой памяти:
{facts}

Текущий разговор (формат «[id] время автор → [ответ на id]: текст»):
{messages}"""


def format_facts(facts: list[Fact]) -> str:
    if not facts:
        return "(ничего не найдено)"
    return "\n".join(f"[{f.id}] {f.text}" for f in facts)


async def run_summarizer(
    llm: LLM,
    model: str,
    summary: list[Topic],
    messages: list[Message],
    facts: list[Fact],
    filter_reason: str,
    bot_name: str,
) -> tuple[SummaryResult, LLMCall]:
    system = SYSTEM.format(bot=bot_name)
    prompt = PROMPT.format(
        reason=filter_reason or "(не указано)",
        topics=format_topics(summary),
        facts=format_facts(facts),
        messages=format_messages(messages),
    )
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=8000)
    d = call.parsed or {}

    # факты: только из найденных, текст берём из найденного (дословно), без повторов
    found = {f.id: f for f in facts}
    kept_facts: list[Fact] = []
    for item in d.get("relevant_facts") or []:
        fid = s(item.get("id")) if isinstance(item, dict) else ""
        if fid in found and found[fid] not in kept_facts:
            kept_facts.append(found[fid])

    # key_messages: только id из набора, без повторов, в порядке ответа модели
    ids = {m.id for m in messages}
    keys: list[str] = []
    for mid in d.get("key_messages") or []:
        mid = s(str(mid)) if mid is not None else ""
        if mid in ids and mid not in keys:
            keys.append(mid)

    topics = [s(t) for t in d.get("relevant_topics") or [] if s(t)]
    return SummaryResult(situation=s(d.get("situation")), relevant_topics=topics, relevant_facts=kept_facts, key_messages=keys), call
