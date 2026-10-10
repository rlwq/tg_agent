"""Агент-летописец: по необработанным сообщениям и найденным фактам решает, что записать в долгую память,
и нормализует найденные факты (docs/agents/chronicler.md). Работает в каждом цикле, где есть новые сообщения
людей, после поиска фактов; разово по всей памяти — python -m tgbot.normalize.

Факты во входе пронумерованы 1, 2, 3; код переводит номер в id факта. Неверное изменение пропускается и
попадает в лог как поправка, остальные выполняет оркестратор."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from tgbot.agents.common import format_messages_plain, now_line, s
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

SYSTEM = """Ты ведёшь долгую память чат-бота, который общается в чате друзей. Сообщения бота подписаны «Бот».

Прочитай необработанные сообщения и реши, что из них стоит запомнить надолго. Найденные факты — то, что \
память уже знает по этой теме. Что там уже есть, не добавляй снова. Ответ — список изменений, обычно пустой:
- add: новый факт в text, fact: 0;
- update: заменить факт из списка. fact — его номер, text — новый текст целиком;
- delete: удалить факт из списка. fact — номер, text пустой.

Память нормализована, как таблицы в реляционной базе:
1. Атомарность. Один факт — одна связь: кто, отношение, значение. Без «и» между разными свойствами, \
без «;», «как …», «а …», без уточнений в скобках и тире-пояснений.
2. Одно имя на человека, как первичный ключ: настоящее имя или как он просит себя называть. Все факты \
о человеке пишутся через это имя. Клички, ники и подписи в Telegram — отдельные факты-связи: \
«У Ефима кличка Пончик», «Ефим в Telegram — @efim_k», «Ефим подписан в чате как Efimka».
3. Без повторов. Каждое свойство хранится в одном факте. Общее для нескольких людей — отдельным фактом \
о связи между ними, а свойства каждого — своими фактами.
4. Без источника: не «Игнат сказал, что…», не «Игнат называет…». Только сам факт.
5. Без местоимений; относительные даты («завтра», «в субботу») пересчитаны от «Сейчас» в день и месяц.

Пример (имена в примерах выдуманные, таких людей в чате нет). «Ефим Котов (Пончик) учится в НГУ \
на программиста, как Игнат и Зоя; бывший одноклассник Зои» нормализуется в шесть фактов:
- У Ефима Котова кличка Пончик
- Ефим Котов учится в НГУ на программиста
- Игнат учится в НГУ
- Зоя учится в НГУ
- Ефим Котов, Игнат и Зоя учатся вместе
- Ефим Котов и Зоя учились в одном классе

Найденные факты, записанные не по этим правилам, исправляй, даже если о них сейчас не говорят: update \
превращает старый факт в один атомарный, add добавляет остальные части; часть, которая уже есть \
в другом факте, не добавляй. Если исправить факт без потери смысла нельзя (например, неизвестно, \
чей одноклассник), оставь его как есть. Факт, который уже записан по правилам, не трогай: update \
с тем же текстом не нужен. Если необработанных сообщений нет, только приведи найденные факты к этим правилам.

delete — только в двух случаях: факт дословно или по смыслу повторяет другой факт из списка, \
или переписка прямо говорит, что он неверен. Неполный, кривой или непохожий на правду факт не повод \
удалять. Два факта, которые лишь кажутся противоречивыми («родился 16 октября», «празднует 17 октября»), \
оставь оба, пока в переписке не скажут, какой верный.

Что запоминать: кто есть кто, клички, отношения, учёба и работа, предпочтения, договорённости, даты \
вроде дней рождения, местные словечки чата. Не запоминай болтовню, шутки, настроение и то, что \
перестанет быть правдой через день."""

PROMPT = """Сейчас: {now}

Найденные факты:
{facts}

Текущий разговор (формат «что ответил → кому ответил»):
{messages}

Необработанные сообщения:
{new}"""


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


def build_prompt(facts: list[Fact], messages: list[Message], new_ids: set[str], now: datetime | None = None) -> str:
    return PROMPT.format(
        now=now_line(now or datetime.now(UTC)),
        facts="\n".join(f"{i}. {f.text}" for i, f in enumerate(facts, 1)) or "(нет)",
        messages=format_messages_plain([m for m in messages if m.id not in new_ids]),
        new=format_messages_plain([m for m in messages if m.id in new_ids], context=messages),
    )


async def run_chronicler(
    llm: LLM, model: str, facts: list[Fact], messages: list[Message], new_ids: set[str]
) -> ChronicleResult:
    """Один вызов модели и проверка ответа. StepFailed (модель не ответила по схеме) пробрасывается."""
    # без лимита: при нормализации модель долго думает, и thinking съедал весь ответ
    call = await llm.json(STEP, model, SYSTEM, build_prompt(facts, messages, new_ids), SCHEMA, max_tokens=MAX_OUTPUT)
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
