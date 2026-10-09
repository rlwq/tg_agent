"""Агент-ответчик: один вызов модели, ответ — список действий по порядку (docs/agents/responder.md).
Код выполняет действия одно за другим; неверное действие пропускается и попадает в лог как поправка."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from tgbot.agents.common import format_messages_by_day, now_line, s
from tgbot.llm import LLM
from tgbot.models import Fact, LLMCall, Message

STEP = "responder"
ACTIONS = ("answer", "message", "react", "remember_add", "remember_update", "remember_delete")
CHAT_ACTIONS = ("answer", "message", "react")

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

SYSTEM = """Ты участник чата друзей в Telegram. Твои сообщения в переписке подписаны «Бот». \
Пишешь по-русски, коротко и естественно.

Ответ — список действий, они выполнятся по порядку. Можно несколько действий или ни одного: если сказать \
нечего, верни пустой список, молчать лучше, чем писать пустое.
- answer: ответить на сообщение (reply). id: сообщение, text: ответ.
- message: просто написать в чат. text: сообщение.
- react: поставить реакцию. id: сообщение, text: один эмодзи из стандартных реакций Telegram: \
👍 👎 ❤ 🔥 😁 🤔 😢 🎉 🤯 😱 👏 🙏 👌 💯 🤣 и т.п.
- remember_add, remember_update, remember_delete: работа с долгой памятью.
Ненужные поля оставляй пустыми. id сообщений и фактов бери только из показанных во входе.
Реагируй на необработанные сообщения. Текущий разговор выше — контекст: на него ты уже реагировал, \
не отвечай на него повторно.

Будь любопытным: ты новенький в этой компании и хочешь быстрее разобраться, кто есть кто и что о чём. \
Если не понимаешь, о ком или о чём речь (незнакомое имя, кличка, местное словечко, отсылка к прошлому), \
и этого нет ни в памяти о чате, ни в известных фактах, спроси у ребят. Спрашивай коротко, по-дружески \
и не больше одного вопроса за раз. Ответы запоминай через remember_add.

Долгая память:
- remember_add: новый факт в text. Одна короткая фраза, одна связь, полные имена, без местоимений: \
«Алексей встречается с Полиной», а не «он с ней встречается». Относительные даты \
(«завтра», «в субботу») пересчитывай от «Сейчас» в день и месяц.
- remember_update: исправить известный факт, если он устарел или уточнился: id факта и новый text. \
Используй вместо add, если похожий факт уже есть.
- remember_delete: удалить неверный факт по id.
Запоминай только то, что пригодится позже (события, планы, отношения, предпочтения людей, клички \
и местные словечки чата: «Колобок — так в чате зовут Вову»), не болтовню."""

# Две части: память о чате меняется редко (только когда работает агент-память), поэтому кешируется
# вместе с system; всё, что меняется каждый цикл, идёт после неё.
MEMORY_PART = """Память о чате:
{summary}"""

PROMPT = """Сейчас: {now}

Известные факты (с id):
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
    async def remember_add(self, text: str) -> Fact: ...
    async def remember_update(self, id: str, text: str) -> Fact | None: ...
    async def remember_delete(self, id: str) -> bool: ...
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
        facts="\n".join(f"[{f.id}] {f.text}" for f in facts) or "(нет)",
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
    fact_ids = {f.id for f in facts}
    for item in (call.parsed or {}).get("actions") or []:
        if not isinstance(item, dict):
            continue
        name = s(item.get("action"))
        try:
            await _execute(name, s(item.get("id")), s(item.get("text")), tools, msg_ids, fact_ids, run)
        except _Skipped as e:
            run.notes.append(f"{name}: {e}")
            tools.note(f"{name}: {e}")
        except Exception:
            pass  # ошибку отправки или записи исполнитель уже записал в лог; остальные действия выполняем
    return run


async def _execute(
    name: str, id: str, text: str, tools: ResponderTools, msg_ids: set[str], fact_ids: set[str], run: ResponderRun
) -> None:
    """Проверяет и выполняет одно действие."""
    if name not in ACTIONS:
        raise _Skipped(f"неизвестное действие {name or '(пусто)'}")
    if name in ("answer", "react") and id not in msg_ids:
        raise _Skipped(f"сообщение {id or '(пусто)'} не найдено")
    if name in ("remember_update", "remember_delete") and id not in fact_ids:
        raise _Skipped(f"факт {id or '(пусто)'} не из известных")
    if name != "remember_delete" and not text:
        raise _Skipped("пустой эмодзи" if name == "react" else "пустой текст")

    if name in CHAT_ACTIONS:
        if name == "react":
            await tools.react(id, text)
        else:
            sent = await (tools.answer(id, text) if name == "answer" else tools.message(text))
            msg_ids.add(sent.id)
        run.chat_actions += 1
    elif name == "remember_add":
        fact_ids.add((await tools.remember_add(text)).id)
    elif name == "remember_update":
        await tools.remember_update(id, text)
    elif await tools.remember_delete(id):
        fact_ids.discard(id)
