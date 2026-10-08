"""Агент-ответчик: цепочка туллов (docs/agents/responder.md). Код выполняет каждый вызов сразу и
возвращает модели результат; неверный вызов не выполняется, модель получает ошибку и может поправиться."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from tgbot.agents.common import format_messages, s
from tgbot.llm import LLM
from tgbot.models import Fact, LLMCall, Message, StepFailed, SummaryResult

STEP = "responder"
CHAT_TOOLS = ("answer", "message", "react")


def _tool(name: str, description: str, **props: str) -> dict:
    """Строгая схема тулла: все поля строки, все обязательны, лишние запрещены."""
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {k: {"type": "string", "description": d} for k, d in props.items()},
            "required": list(props),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool("answer", "Ответить на конкретное сообщение чата (reply).",
          reply_to="id сообщения, на которое отвечаешь", text="текст ответа"),
    _tool("message", "Просто написать сообщение в чат.", text="текст сообщения"),
    _tool("react", "Поставить реакцию на сообщение.",
          message_id="id сообщения", emoji="один эмодзи из стандартных реакций Telegram"),
    _tool("remember_add", "Записать новый факт в долгую память.", text="факт одной короткой фразой"),
    _tool("remember_update", "Заменить текст известного факта.", id="id факта", text="новый текст факта"),
    _tool("remember_delete", "Удалить неверный факт.", id="id факта"),
]
TOOL_NAMES = {t["name"] for t in TOOLS}

SYSTEM = """Тебя зовут «{bot}». Ты участник чата друзей в Telegram, а не ассистент. Пишешь по-русски, коротко и естественно, как живой человек в переписке: без приветствий, списков и канцелярита.

Действуешь только через туллы. Можно сделать несколько действий подряд или ни одного:
- answer: ответить на конкретное сообщение (reply).
- message: просто написать в чат.
- react: поставить реакцию на сообщение (один эмодзи из стандартных реакций Telegram: 👍 👎 ❤ 🔥 😁 🤔 😢 🎉 🤯 😱 👏 🙏 👌 💯 🤣 и т.п.).
- remember_add, remember_update, remember_delete: работа с долгой памятью.
Если сказать нечего, ничего не вызывай: молчать лучше, чем писать пустое. Когда закончил, ответь без вызова туллов. Обычный текст вне туллов в чат не попадает.

Пиши коротко, по делу и в тоне чата. Не пересказывай чужие сообщения, не задавай дежурных вопросов. Не дроби одну мысль на несколько сообщений.

id сообщений бери только из показанных во входе или из результатов своих туллов.

Долгая память:
- remember_add: новый факт. Одна короткая фраза, одна связь, полные имена, без местоимений: «Алексей встречается с Полиной», а не «он с ней встречается».
- remember_update: исправить известный факт, если он устарел или уточнился. Используй вместо add, если похожий факт уже есть.
- remember_delete: удалить неверный факт.
Для update и delete только id из списка известных фактов. Запоминай только то, что пригодится позже (события, планы, отношения, предпочтения людей), не болтовню."""

PROMPT = """Что происходит: {situation}

Связанные темы из прошлого: {topics}

Известные факты (с id):
{facts}

Ключевые сообщения:
{key_messages}

Последние сообщения чата (формат «[id] время автор → [ответ на id]: текст»):
{recent}"""


class ResponderTools(Protocol):
    """Исполнитель туллов. Реализует оркестратор: действие выполняется сразу.
    Исключение из answer/message/react = ошибка отправки."""

    async def answer(self, reply_to: str, text: str) -> Message: ...
    async def message(self, text: str) -> Message: ...
    async def react(self, message_id: str, emoji: str) -> None: ...
    async def remember_add(self, text: str) -> tuple[Fact, Fact | None]: ...
    async def remember_update(self, id: str, text: str) -> Fact | None: ...
    async def remember_delete(self, id: str) -> bool: ...
    def note(self, text: str) -> None:
        """Отклонённый вызов («поправка: …») в момент, когда он случился: для порядка строк в логе."""


@dataclass
class ResponderRun:
    calls: list[LLMCall] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # отклонённые вызовы (поправки)
    chat_actions: int = 0  # выполненные действия в чате
    final_text: str = ""


class _Rejected(Exception):
    """Вызов не прошёл проверку кода: модель получает текст ошибки, в лог идёт поправка."""


class _Failed(Exception):
    """Вызов прошёл проверку, но не выполнился (ошибка отправки или записи)."""


def build_prompt(summary: SummaryResult, key_messages: list[Message], recent: list[Message]) -> str:
    recent_ids = {m.id for m in recent}
    keys = [m for m in key_messages if m.id not in recent_ids]
    return PROMPT.format(
        situation=summary.situation or "(нет)",
        topics=", ".join(f"«{t}»" for t in summary.relevant_topics) or "(нет)",
        facts="\n".join(f"[{f.id}] {f.text}" for f in summary.relevant_facts) or "(нет)",
        key_messages=format_messages(keys) if keys else "(только последние)",
        recent=format_messages(recent),
    )


async def run_responder(
    llm: LLM,
    model: str,
    summary: SummaryResult,
    key_messages: list[Message],
    recent: list[Message],
    bot_name: str,
    tools: ResponderTools,
    max_turns: int = 20,
) -> ResponderRun:
    """Цепочка до хода без туллов. max_turns: защита от зацикливания, не лимит действий.
    StepFailed пробрасывается с накопленными вызовами; выполненные действия остаются выполненными."""
    system = SYSTEM.format(bot=bot_name)
    messages: list[dict] = [{"role": "user", "content": build_prompt(summary, key_messages, recent)}]
    msg_ids = {m.id for m in key_messages} | {m.id for m in recent}
    fact_ids = {f.id for f in summary.relevant_facts}
    run = ResponderRun()

    for _ in range(max_turns):
        try:
            turn = await llm.tools(STEP, model, system, messages, TOOLS)
        except StepFailed as e:
            e.calls = run.calls + e.calls
            raise
        run.calls.append(turn.call)
        run.final_text = turn.text
        if not turn.tool_uses:
            return run
        messages.append({"role": "assistant", "content": turn.content})
        results = []
        for tu in turn.tool_uses:
            is_error = False
            try:
                content = await _execute(tu.name, tu.input or {}, tools, msg_ids, fact_ids, run)
            except _Rejected as e:
                content, is_error = str(e), True
                run.notes.append(f"{tu.name}: {e}")
                tools.note(f"{tu.name}: {e}")
            except _Failed as e:
                content, is_error = str(e), True
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})

    note = f"цепочка оборвана: {max_turns} обращений к модели"
    run.notes.append(note)
    tools.note(note)
    return run


async def _execute(
    name: str, args: dict, tools: ResponderTools, msg_ids: set[str], fact_ids: set[str], run: ResponderRun
) -> str:
    """Проверяет и выполняет один вызов. Возвращает строку результата для модели."""
    if name not in TOOL_NAMES:
        raise _Rejected(f"неизвестный тулл {name}")
    text = s(args.get("text"))
    if name in ("answer", "react"):
        mid = s(str(args.get("reply_to" if name == "answer" else "message_id") or ""))
        if mid not in msg_ids:
            raise _Rejected(f"сообщение {mid or '(пусто)'} не найдено")
    if name in ("answer", "message", "remember_add", "remember_update") and not text:
        raise _Rejected("пустой текст")
    emoji = s(args.get("emoji"))
    if name == "react" and not emoji:
        raise _Rejected("пустой эмодзи")
    if name in ("remember_update", "remember_delete"):
        fid = s(args.get("id"))
        if fid not in fact_ids:
            raise _Rejected(f"факт {fid or '(пусто)'} не из известных")

    if name in CHAT_TOOLS:
        try:
            if name == "react":
                await tools.react(mid, emoji)
                run.chat_actions += 1
                return "реакция поставлена"
            sent = await (tools.answer(mid, text) if name == "answer" else tools.message(text))
        except Exception as e:
            raise _Failed(f"не отправилось: {e or type(e).__name__}") from None
        run.chat_actions += 1
        msg_ids.add(sent.id)
        return f"отправлено, id {sent.id}"

    try:
        if name == "remember_add":
            fact, dup = await tools.remember_add(text)
            fact_ids.add(fact.id)
            if dup is None:
                return f"добавлен {fact.id}"
            fact_ids.add(dup.id)  # модели предлагают обновить похожий: его id тоже валиден
            return (f"добавлен {fact.id}; похожий факт уже есть: [{dup.id}] {dup.text}, "
                    f"если это одно и то же, обнови {dup.id} и удали {fact.id}")
        if name == "remember_update":
            if await tools.remember_update(fid, text) is None:
                raise _Failed(f"факт {fid} не найден")
            return f"{fid} обновлён"
        else:  # remember_delete
            if not await tools.remember_delete(fid):
                raise _Failed(f"факт {fid} не найден")
            fact_ids.discard(fid)
            return f"{fid} удалён"
    except _Failed:
        raise
    except Exception as e:
        raise _Failed(f"не записалось: {e or type(e).__name__}") from None
