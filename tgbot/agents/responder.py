"""Агент-ответчик: одно действие в чате + что запомнить. Код проверяет и правит выход модели."""

from __future__ import annotations

from tgbot.agents.common import CHAT_STYLE, NULLABLE_STR, format_messages, s
from tgbot.llm import LLM
from tgbot.models import LLMCall, Message, RememberOp, ResponderResult, SummaryResult

STEP = "responder"

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answer", "message", "react", "silent"]},
        "reply_to": NULLABLE_STR,
        "text": NULLABLE_STR,
        "emoji": NULLABLE_STR,
        "remember": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "update", "delete"]},
                    "id": NULLABLE_STR,
                    "text": NULLABLE_STR,
                },
                "required": ["op", "id", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["action", "reply_to", "text", "emoji", "remember"],
    "additionalProperties": False,
}

SYSTEM = """Тебя зовут «{bot}». {style}

Выбери ОДНО действие в чате:
- "answer": ответить на конкретное сообщение (reply). Нужны reply_to (id сообщения из входа) и text.
- "message": просто написать в чат. Нужен text.
- "react": поставить реакцию на сообщение. Нужны reply_to и emoji (один эмодзи, из стандартных реакций \
Telegram: 👍 👎 ❤ 🔥 😁 🤔 😢 🎉 🤯 😱 👏 🙏 👌 💯 🤣 и т.п.).
- "silent": ничего не делать. Это нормально, если сказать нечего: молчать лучше, чем писать пустое.
Неиспользуемые поля ставь null. reply_to бери только из id, показанных во входе.

Пиши коротко, по делу и в тоне чата. Не пересказывай чужие сообщения, не задавай дежурных вопросов.

remember: что записать в долгую память (работает при любом действии, может быть пустым списком):
- {{"op": "add", "id": null, "text": "..."}}: новый факт. Одна короткая фраза, одна связь, полные имена, \
без местоимений: «Алексей встречается с Полиной», а не «он с ней встречается».
- {{"op": "update", "id": "<id>", "text": "..."}}: исправить известный факт, если он устарел или уточнился. \
Используй вместо add, если похожий факт уже есть.
- {{"op": "delete", "id": "<id>", "text": null}}: удалить неверный факт.
Для update и delete только id из списка известных фактов. Запоминай только то, что пригодится позже \
(события, планы, отношения, предпочтения людей), не болтовню.

Ответ строго JSON по схеме."""

PROMPT = """Что происходит: {situation}

Связанные темы из прошлого: {topics}

Известные факты (с id):
{facts}

Ключевые сообщения:
{key_messages}

Последние сообщения чата (формат «[id] время автор → [ответ на id]: текст»):
{recent}"""


async def run_responder(
    llm: LLM,
    model: str,
    summary: SummaryResult,
    key_messages: list[Message],
    recent: list[Message],
    bot_name: str,
) -> tuple[ResponderResult, LLMCall, list[str]]:
    """Возвращает результат, вызов и замечания о правках кода (для лога)."""
    recent_ids = {m.id for m in recent}
    keys = [m for m in key_messages if m.id not in recent_ids]
    facts = "\n".join(f"[{f.id}] {f.text}" for f in summary.relevant_facts) or "(нет)"
    prompt = PROMPT.format(
        situation=summary.situation or "(нет описания)",
        topics=", ".join(f"«{t}»" for t in summary.relevant_topics) or "(нет)",
        facts=facts,
        key_messages=format_messages(keys) if keys else "(только последние)",
        recent=format_messages(recent),
    )
    system = SYSTEM.format(bot=bot_name, style=CHAT_STYLE)
    call = await llm.json(STEP, model, system, prompt, SCHEMA, max_tokens=16000)
    result, notes = check_result(call.parsed or {}, valid_msg_ids={m.id for m in key_messages} | recent_ids,
                                 valid_fact_ids={f.id for f in summary.relevant_facts})
    return result, call, notes


def check_result(d: dict, valid_msg_ids: set[str], valid_fact_ids: set[str]) -> tuple[ResponderResult, list[str]]:
    """Правила кода для выхода ответчика. Возвращает исправленный результат и замечания."""
    notes: list[str] = []
    action = d.get("action")
    if action not in ("answer", "message", "react", "silent"):
        notes.append(f"неизвестное действие {action!r} → silent")
        action = "silent"
    reply_to = s(str(d["reply_to"])) if d.get("reply_to") is not None else ""
    text = s(d.get("text"))
    emoji = s(d.get("emoji"))

    if action == "answer" and reply_to not in valid_msg_ids:
        notes.append(f"reply_to {reply_to or 'пусто'} не найден → message")
        action = "message"
    if action == "react":
        if reply_to not in valid_msg_ids:
            notes.append(f"реакция без валидного reply_to ({reply_to or 'пусто'}) → silent")
            action = "silent"
        elif not emoji:
            notes.append("реакция без эмодзи → silent")
            action = "silent"
    if action in ("answer", "message") and not text:
        notes.append(f"{action} с пустым текстом → silent")
        action = "silent"

    result = ResponderResult(action=action)
    if action in ("answer", "react"):
        result.reply_to = reply_to
    if action in ("answer", "message"):
        result.text = text
    if action == "react":
        result.emoji = emoji

    for item in d.get("remember") or []:
        if not isinstance(item, dict):
            continue
        op, fid, ftext = item.get("op"), s(item.get("id")), s(item.get("text"))
        if op == "add":
            if not ftext:
                notes.append("пустой факт для add отброшен")
                continue
            result.remember.append(RememberOp(op="add", text=ftext))
        elif op in ("update", "delete"):
            if fid not in valid_fact_ids:
                notes.append(f"{op} факта {fid or 'без id'}: id не из найденных → отброшено")
                continue
            if op == "update":
                if not ftext:
                    notes.append(f"update факта {fid} с пустым текстом → отброшено")
                    continue
                result.remember.append(RememberOp(op="update", id=fid, text=ftext))
            else:
                result.remember.append(RememberOp(op="delete", id=fid))
        else:
            notes.append(f"неизвестная операция памяти {op!r} → отброшено")
    return result, notes
