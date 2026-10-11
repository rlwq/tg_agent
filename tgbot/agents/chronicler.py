"""Агент-летописец: по необработанным сообщениям и найденным фактам решает, что записать в память о мире,
и нормализует найденные факты (docs/agents/chronicler.md). Работает в каждом цикле, где есть новые сообщения
людей, после поиска фактов; разово по всей памяти — python -m tgbot.normalize.

Факты во входе пронумерованы 1, 2, 3; код переводит номер в id факта. Неверное изменение пропускается и
попадает в лог как поправка, остальные выполняет оркестратор."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from tgbot.agents.common import format_messages_plain, now_line, s
from tgbot import prompts
from tgbot.llm import LLM, MAX_OUTPUT
from tgbot.models import Fact, LLMCall, Message

STEP = "chronicler"
ACTIONS = ("add", "update", "delete")

SCHEMA = {
    "type": "object",
    "properties": {
        "changes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "fact": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["action", "fact", "text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["changes"],
    "additionalProperties": False,
}


@dataclass
class Change:
    """Изменение в порядке ответа модели. action: add, update, delete — проверено, fact — факт из списка
    для update и delete; skipped — код не принял изменение, причина в text."""

    action: str
    text: str
    fact: Fact | None = None


@dataclass
class ChronicleResult:
    changes: list[Change] = field(default_factory=list)
    call: LLMCall | None = None

    @property
    def skipped(self) -> list[str]:
        return [c.text for c in self.changes if c.action == "skipped"]


def build_prompt(
    facts: list[Fact], messages: list[Message], new_ids: set[str], now: datetime | None = None, summary: str = ""
) -> str:
    return prompts.render(
        STEP, "prompt",
        summary=summary or "(пусто)",
        now=now_line(now or datetime.now(UTC)),
        facts="\n".join(f"{i}. {f.text}" for i, f in enumerate(facts, 1)) or "(нет)",
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )


async def run_chronicler(
    llm: LLM, model: str, facts: list[Fact], messages: list[Message], new_ids: set[str], summary: str = ""
) -> ChronicleResult:
    """Один вызов модели и проверка ответа. StepFailed (модель не ответила по схеме) пробрасывается.
    summary — память о чате: контекст, чтобы понять, о ком и о чём новые сообщения."""
    # без лимита: при нормализации модель долго думает, и thinking съедал весь ответ
    prompt = build_prompt(facts, messages, new_ids, summary=summary)
    call = await llm.json(STEP, model, prompts.text(STEP, "system"), prompt, SCHEMA, max_tokens=MAX_OUTPUT)
    result = ChronicleResult(call=call)
    for item in (call.parsed or {}).get("changes") or []:
        if not isinstance(item, dict):
            continue
        action, text, n = s(item.get("action")), s(item.get("text")), item.get("fact")
        if action not in ACTIONS:
            result.changes.append(Change("skipped", f"неизвестное действие {action or '(пусто)'}"))
        elif action != "add" and not (isinstance(n, int) and 1 <= n <= len(facts)):
            result.changes.append(Change("skipped", f"{action}: факта {n} нет в списке"))
        elif action != "delete" and not text:
            result.changes.append(Change("skipped", f"{action}: пустой текст"))
        else:
            result.changes.append(Change(action, text, None if action == "add" else facts[n - 1]))
    return result
