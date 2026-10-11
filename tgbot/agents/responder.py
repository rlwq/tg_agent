"""Агент-ответчик: один вызов модели, ответ — список действий в чате по порядку (docs/agents/responder.md).
Факты он не пишет, это дело летописца (tgbot/agents/chronicler.py).
Код выполняет действия одно за другим; неверное действие пропускается и попадает в лог как поправка."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from tgbot.agents.common import format_messages_by_day, now_line, s
from tgbot import prompts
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
    # Две части: память о чате меняется редко (только когда работает агент памяти о чате), поэтому кешируется
    # вместе с system; всё, что меняется каждый цикл, идёт после неё. Граница — конец абзаца с {summary}
    return prompts.render_parts(
        STEP, "prompt", after="summary",
        summary=summary or "(пусто)",
        now=now_line(now),
        facts="\n".join(f"- {f.text}" for f in facts) or "(нет)",
        messages=format_messages_by_day([m for m in messages if m.id not in new_ids]),
        new=format_messages_by_day([m for m in messages if m.id in new_ids], context=messages),
    )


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
    system = prompts.render(STEP, "system", reactions=" ".join(REACTIONS))
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=8000)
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
