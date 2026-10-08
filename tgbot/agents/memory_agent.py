"""Агент-память: через туллы либо ничего не делает, либо сдвигает закреплённое и заменяет сводку.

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

TOOLS = [
    {
        "name": "do_nothing",
        "description": "Ничего не меняет.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "shift_chat",
        "description": "Сдвигает закреплённое и заменяет сводку целиком.",
        "input_schema": {
            "type": "object",
            "properties": {
                "new_pinned_id": {"type": "string"},
                "summary": {"type": "array", "items": TOPIC_SCHEMA},
            },
            "required": ["new_pinned_id", "summary"],
            "additionalProperties": False,
        },
    },
]

SYSTEM = """Ты ведёшь кратковременную память бота «{bot}» в чате друзей. Работаешь как память человека \
в разговоре: перед глазами немного свежих сообщений (около 20–30), зато сводка по всему диалогу глубокая \
и подробная.

Тебе дают сводку прошлых тем и текущий разговор: сообщения от закреплённого (самого старого) до последнего.

Реши, нужно ли сдвигать разговор, и вызови ровно один тулл:
- do_nothing: текущий разговор ещё про одну тему и не разросся. Ничего не меняем.
- shift_chat: тема сменилась или разговор разросся. Передай new_pinned_id и полную новую сводку.

Правила для shift_chat:
1. new_pinned_id: id сообщения, с которого начнётся текущий разговор. Всё, что раньше, уходит в сводку. \
Двигай смело: оставь перед глазами только то, что относится к текущей теме, примерно последние 20–30 сообщений \
или меньше. Можно только вперёд, id только из списка. Последние сообщения (свежая цепочка) всегда остаются \
в текущем разговоре.
2. summary: ПОЛНАЯ новая сводка = все старые темы (не теряй их, можно дополнять) + срезанные сообщения, \
свёрнутые в темы. Для каждой темы: title (коротко), who_said_what (кто что сказал и решил, с именами, \
подробно: цифры, даты, договорённости, мнения), from_ts и to_ts (время первого и последнего сообщения \
темы в формате «ДД.ММ ЧЧ:ММ»). Важные факты из срезанного сохраняй, даже если тема уже сменилась. \
Порядок тем хронологический."""

PROMPT = """Сводка прошлых тем:
{topics}

Текущий разговор (формат «[id] дата время автор → [ответ на id]: текст»):
{messages}"""


def _topics(raw: object) -> list[Topic]:
    topics = []
    for t in raw if isinstance(raw, list) else []:
        if not isinstance(t, dict) or not s(t.get("title")):
            continue  # темы без названия отбрасываем
        topics.append(
            Topic(
                title=s(t.get("title")),
                who_said_what=s(t.get("who_said_what")),
                from_ts=s(t.get("from_ts")),
                to_ts=s(t.get("to_ts")),
            )
        )
    return topics


async def run_memory_agent(
    llm: LLM, model: str, summary: list[Topic], messages: list[Message], bot_name: str
) -> tuple[MemoryResult | None, LLMCall, list[str]]:
    """None = do_nothing (или тулл не вызван). Третий элемент: замечания для лога."""
    system = SYSTEM.format(bot=bot_name)
    prompt = PROMPT.format(topics=format_topics(summary), messages=format_messages(messages, with_date=True))
    turn = await llm.tools(STEP, model, system, [{"role": "user", "content": prompt}], TOOLS)
    notes: list[str] = []
    if not turn.tool_uses:
        notes.append("тулл не вызван, считаем do_nothing")
        return None, turn.call, notes
    if len(turn.tool_uses) > 1:
        notes.append(f"вызвано {len(turn.tool_uses)} туллов, взят первый")
    tu = turn.tool_uses[0]
    if tu.name != "shift_chat":
        return None, turn.call, notes
    result = MemoryResult(new_pinned_id=s(tu.input.get("new_pinned_id")), summary=_topics(tu.input.get("summary")))
    return result, turn.call, notes
