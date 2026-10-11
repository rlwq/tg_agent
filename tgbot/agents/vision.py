"""Зрение: описывает фото из нового сообщения словами, чтобы остальные агенты его «увидели».

Видит картинку, память о чате и текущий разговор. Описание встаёт в текст сообщения на место «[фото]».
Одно фото описывается один раз, с тем контекстом, который есть в этот момент. Кеша по самой картинке нет:
то же фото в новом сообщении описывается заново, потому что разговор вокруг уже другой.
"""

from __future__ import annotations

from tgbot.agents.common import format_messages_plain, s
from tgbot import prompts
from tgbot.llm import LLM
from tgbot.models import LLMCall, Message

STEP = "vision"
PHOTO = "[фото]"  # пометка фото в тексте сообщения, пока его не описали (ставит tgbot.telegram)

SCHEMA = {
    "type": "object",
    "properties": {"description": {"type": "string"}},
    "required": ["description"],
    "additionalProperties": False,
}


def described(text: str, description: str) -> str:
    """Текст сообщения с описанием на месте пометки: «[фото] подпись» → «[фото: описание] подпись»."""
    rest = text.removeprefix(PHOTO).strip()
    return f"[фото: {description}]" + (f" {rest}" if rest else "")


async def run_vision(
    llm: LLM, model: str, image: bytes, message: Message, summary: str, messages: list[Message]
) -> tuple[str, LLMCall]:
    """Один вызов модели с картинкой. Возвращает описание одной строкой, без квадратных скобок
    (они заняты пометкой); пустое описание — модель ничего не разобрала."""
    prompt = prompts.render(
        STEP, "prompt",
        summary=summary or "(пусто)",
        messages=format_messages_plain([m for m in messages if m.id != message.id]),
        message=format_messages_plain([message], context=messages),
    )
    call = await llm.json(STEP, model, prompts.text(STEP, "system"), prompt, SCHEMA, max_tokens=4000, images=[image])
    text = " ".join(s((call.parsed or {}).get("description")).split())
    return text.replace("[", "(").replace("]", ")"), call
