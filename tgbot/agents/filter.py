"""Агент-фильтр: идти ли дальше по циклу и нужно ли обновить кратковременную память."""

from __future__ import annotations

from tgbot.agents.common import format_messages, format_topics, s
from tgbot.llm import LLM
from tgbot.models import FilterResult, LLMCall, Message, Topic, Trigger, TriggerKind

STEP = "filter"

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["pass", "skip"]},
        "memory_flag": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["decision", "memory_flag", "reason"],
    "additionalProperties": False,
}

TRIGGER_WORDS = {
    TriggerKind.PING: "ping: бота упомянули или ответили на его сообщение",
    TriggerKind.AFTER_SILENCE: "after_silence: первое сообщение после долгого молчания чата",
    TriggerKind.BURST_PAUSE: "burst_pause: цепочка быстрых сообщений затихла",
    TriggerKind.BURST_N: "burst_n: цепочка идёт долго без пауз",
}

SYSTEM = """Ты фильтр для бота «{bot}», который живёт в чате друзей как обычный участник.
Ты не пишешь ответ и не выбираешь действие. Ты решаешь только две вещи.

1. decision:
- "pass": у бота есть повод ответить (к нему обратились, спросили его мнение, вопрос повис без ответа, \
он может по-настоящему помочь или пошутить к месту) ИЛИ в новых сообщениях есть что запомнить надолго \
(факты о людях: события, планы, отношения, предпочтения).
- "skip": повода нет. Бот не лезет в каждый разговор: друзья болтают между собой, и без явного повода \
склоняйся к "skip".
- Если триггер ping, по умолчанию "pass". "skip" при пинге только если он явно не требует ответа \
(например, бота упомянули в третьем лице мимоходом).

2. memory_flag = true, если в текущем разговоре сменилась тема или он разросся (много сообщений, \
старое уже не нужно перед глазами). Иначе false. Это решение не зависит от decision.

reason: одна короткая строка по-русски, почему так решил (её читают люди в логах).
Ответ строго JSON по схеме."""

PROMPT = """Триггер: {trigger}

Участники чата: {participants}. Бот: {bot}.

Сводка прошлых тем:
{topics}

Текущий разговор (строки со «*» в начале новые с прошлого раза; формат «[id] время автор → [ответ на id]: текст»):
{messages}"""


async def run_filter(
    llm: LLM,
    model: str,
    trigger: Trigger,
    summary: list[Topic],
    messages: list[Message],
    new_ids: set[str],
    bot_name: str,
    participants: list[str],
) -> tuple[FilterResult, LLMCall]:
    system = SYSTEM.format(bot=bot_name)
    prompt = PROMPT.format(
        trigger=TRIGGER_WORDS.get(trigger.kind, str(trigger.kind)),
        participants=", ".join(participants) or "(неизвестны)",
        bot=bot_name,
        topics=format_topics(summary),
        messages=format_messages(messages, new_ids=new_ids),
    )
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=4000)
    d = call.parsed or {}
    decision = "pass" if d.get("decision") == "pass" else "skip"
    result = FilterResult(decision=decision, memory_flag=bool(d.get("memory_flag")), reason=s(d.get("reason")))
    return result, call
