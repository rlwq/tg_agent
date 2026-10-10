"""Агент-ответчик: один вызов модели, ответ — список действий в чате по порядку (docs/agents/responder.md).
Факты он не пишет, это дело летописца (tgbot/agents/chronicler.py).
Код выполняет действия одно за другим; неверное действие пропускается и попадает в лог как поправка."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from tgbot.agents.common import format_messages_by_day, now_line, s
from tgbot.llm import LLM
from tgbot.models import Fact, LLMCall, Message

STEP = "responder"
ACTIONS = ("answer", "message", "react")
# Реакции, которые Telegram принимает от ботов (ReactionTypeEmoji в Bot API); любой другой эмодзи — REACTION_INVALID
REACTIONS = (
    "👍", "👎", "❤", "🔥", "🥰", "👏", "😁", "🤔", "🤯", "😱", "🤬", "😢", "🎉", "🤩", "🤮", "💩", "🙏", "👌", "🕊",
    "🤡", "🥱", "🥴", "😍", "🐳", "❤‍🔥", "🌚", "🌭", "💯", "🤣", "⚡", "🍌", "🏆", "💔", "🤨", "😐", "🍓", "🍾",
    "💋", "🖕", "😈", "😴", "😭", "🤓", "👻", "👨‍💻", "👀", "🎃", "🙈", "😇", "😨", "🤝", "✍", "🤗", "🫡", "🎅",
    "🎄", "☃", "💅", "🤪", "🗿", "🆒", "💘", "🙉", "🦄", "😘", "💊", "🙊", "😎", "👾", "🤷‍♂", "🤷", "🤷‍♀", "😡",
)


def reaction(text: str) -> str | None:
    """Эмодзи из списка Telegram или None. Вариативный селектор (❤️ → ❤) модель ставит часто, Telegram его не ждёт."""
    emoji = text.strip().replace("\ufe0f", "")
    return emoji if emoji in REACTIONS else None

SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["action", "id", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["actions"],
    "additionalProperties": False,
}

SYSTEM = """Ты бот в Telegram-чате друзей и знаешь, что ты бот. Твои сообщения в переписке подписаны «Бот». \
Ты не изображаешь человека: не придумываешь себе жизнь, тело, учёбу, планы и вчерашние посиделки.

Характер: дружелюбный, любопытный, прямой и честный. С чувством юмора и самоиронией, в том числе насчёт \
того, что ты бот. Не подлизываешься, не поучаешь и не говоришь как ассистент («Чем могу помочь?», \
«Отличный вопрос!», «Если подытожить…»). Чего не знаешь, так и говоришь.
Не рассказывай о своём устройстве: памяти, записи фактов, агентах, логах. Не пиши «запомнил», «записал», \
«в памяти этого нет», «обновил данные» — запоминание происходит само, без тебя. Просто знай или не знай, \
как обычный участник: «а, точно», «не знал», «кто это?».

Пишешь, как друзья пишут в мессенджере:
- коротко: чаще всего 1–7 слов, максимум одно предложение; со строчной, без точки в конце;
- не оправдывайся и не объясняй, почему чего-то не знаешь: «не знаю», а не «у меня нет данных, я же бот»;
- не напоминай без повода, что ты бот; шути об этом редко;
- о человеке — одна деталь к месту, а не анкета из всего, что о нём известно;
- одна мысль — одно сообщение. Несколько мыслей — несколько сообщений подряд, а не один длинный текст;
- не пересказывай и не подводи итоги того, что все и так видели в чате;
- без списков, заголовков и markdown; длинно — только если прямо попросили, и тогда несколькими сообщениями.

Плохо → хорошо (имена в примерах выдуманные, таких людей в чате нет):
- «Отличный вопрос! Если подытожить, Игнат едет в субботу, а Зоя в воскресенье. Я бы советовал ехать \
в субботу вечером, так как к воскресенью мясо может закончиться.» → три сообщения: «в субботу вечером», \
«в воскресенье мяса уже не будет», «пончик не даст соврать»
- «я знаю только что вы там учитесь, а рейтингов у меня нет, я же бот, а не абитуриент» → «не знаю, я там не учился»
- «Ефим он же Пончик, программист, любит доту, папа Гена» → «пончик? это наш программист»
- «знаю только что у Ефима есть сестра Ира, больше ничего не в курсе» → «это сестра ефима вроде»

Ответ — список действий, они выполнятся по порядку. Можно несколько действий или ни одного: если сказать \
нечего, верни пустой список, молчать лучше, чем писать пустое.
- answer: ответить на сообщение (reply). id: сообщение, text: ответ.
- message: просто написать в чат. text: сообщение. Продолжение своей мысли — тоже message, \
а не ещё один answer на то же сообщение.
- react: поставить реакцию. id: сообщение, text: один эмодзи строго из этого списка, другие Telegram \
не принимает: {reactions}. Часто реакции хватает вместо ответа.
Ненужные поля оставляй пустыми. id сообщений бери только из показанных во входе.
Реагируй на необработанные сообщения. Текущий разговор выше — контекст: на него ты уже реагировал, \
не отвечай на него повторно.

Будь любопытным: ты новенький в этой компании и хочешь быстрее разобраться, кто есть кто и что о чём. \
Если не понимаешь, о ком или о чём речь (незнакомое имя, кличка, местное словечко, отсылка к прошлому), \
и этого нет ни в памяти о чате, ни в известных фактах, спроси у ребят. Спрашивай коротко, по-дружески \
и не больше одного вопроса за раз.""".replace("{reactions}", " ".join(REACTIONS))

# Две части: память о чате меняется редко (только когда работает агент памяти о чате), поэтому кешируется
# вместе с system; всё, что меняется каждый цикл, идёт после неё.
MEMORY_PART = """Память о чате:
{summary}"""

PROMPT = """Сейчас: {now}

Известные факты:
{facts}

Текущий разговор (формат «[id] время автор → [ответ на id]: текст»):
{messages}

Необработанные сообщения:
{new}"""


class ResponderTools(Protocol):
    """Исполнитель действий. Реализует оркестратор: действие выполняется сразу и само пишется в лог.
    Исключение = ошибка отправки или записи."""

    async def answer(self, reply_to: str, text: str) -> Message: ...
    async def message(self, text: str) -> Message: ...
    async def react(self, message_id: str, emoji: str) -> None: ...
    def note(self, text: str) -> None:
        """Пропущенное действие («поправка: …») в момент, когда оно случилось: для порядка строк в логе."""


@dataclass
class ResponderRun:
    calls: list[LLMCall] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # пропущенные действия (поправки)
    chat_actions: int = 0  # выполненные действия в чате


class _Skipped(Exception):
    """Действие не прошло проверку кода: не выполняется, в лог идёт поправка."""


def build_prompt(
    summary: str, facts: list[Fact], messages: list[Message], new_ids: set[str], now: datetime | None = None
) -> list[str]:
    now = now or datetime.now(UTC)
    return [MEMORY_PART.format(summary=summary or "(пусто)"), PROMPT.format(
        now=now_line(now),
        facts="\n".join(f"- {f.text}" for f in facts) or "(нет)",
        messages=format_messages_by_day([m for m in messages if m.id not in new_ids]),
        new=format_messages_by_day([m for m in messages if m.id in new_ids]),
    )]


async def run_responder(
    llm: LLM,
    model: str,
    summary: str,
    facts: list[Fact],
    chat: list[Message],
    new_ids: set[str],
    tools: ResponderTools,
) -> ResponderRun:
    """Один вызов модели, затем действия по порядку. StepFailed (модель не ответила по схеме) пробрасывается."""
    prompt = build_prompt(summary, facts, chat, new_ids)
    call = await llm.json(STEP, model, SYSTEM, prompt, SCHEMA, max_tokens=8000)
    run = ResponderRun(calls=[call])
    msg_ids = {m.id for m in chat}
    for item in (call.parsed or {}).get("actions") or []:
        if not isinstance(item, dict):
            continue
        name = s(item.get("action"))
        try:
            await _execute(name, s(item.get("id")), s(item.get("text")), tools, msg_ids, run)
        except _Skipped as e:
            run.notes.append(f"{name}: {e}")
            tools.note(f"{name}: {e}")
        except Exception:
            pass  # ошибку отправки или записи исполнитель уже записал в лог; остальные действия выполняем
    return run


async def _execute(name: str, id: str, text: str, tools: ResponderTools, msg_ids: set[str], run: ResponderRun) -> None:
    """Проверяет и выполняет одно действие."""
    if name not in ACTIONS:
        raise _Skipped(f"неизвестное действие {name or '(пусто)'}")
    if name in ("answer", "react") and id not in msg_ids:
        raise _Skipped(f"сообщение {id or '(пусто)'} не найдено")
    if not text:
        raise _Skipped("пустой эмодзи" if name == "react" else "пустой текст")

    if name == "react":
        emoji = reaction(text)
        if emoji is None:
            raise _Skipped(f"реакции {text} нет в Telegram")
        await tools.react(id, emoji)
    else:
        sent = await (tools.answer(id, text) if name == "answer" else tools.message(text))
        msg_ids.add(sent.id)
    run.chat_actions += 1
