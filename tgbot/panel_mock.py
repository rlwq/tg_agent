"""Макет панели на выдуманных данных, без бота и без модели: потыкать и решить, что поправить.

Запуск: uv run python -m tgbot.panel_mock
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tgbot.agents.common import set_timezone
from tgbot.models import Message
from tgbot.panel import ActionView, AgentRun, CallView, CycleView, PanelApp, SessionView

DAY = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)  # 15:00 по Кишинёву


def at(minutes: float) -> datetime:
    return DAY + timedelta(minutes=minutes)


def msg(id: int, minute: float, author: str, text: str, reply_to: int | None = None, bot: bool = False) -> Message:
    return Message(str(id), "Бот" if bot else author, text, at(minute), str(reply_to) if reply_to else None, bot)


CHAT = [
    msg(195, 2, "Вова", "пацаны, в субботу ко мне на дачу?"),
    msg(196, 3, "Тимур", "я за"),
    msg(198, 5, "Лёша", "не знаю пока, могу работать"),
    msg(201, 10, "Вова", "мангал мой, мясо с кого-то"),
    msg(203, 12, "Тимур", "мясо возьму", reply_to=201),
    msg(205, 15, "Бот", "мясо без маринада не прощу", bot=True),
    msg(207, 18, "Лёша", "я после работы сразу к вам"),
    msg(210, 20, "Тимур", "я наверное не смогу, у меня в унике опять сессию перенесли"),
    msg(211, 21, "Вова", "да забей на них", reply_to=210),
]
SUMMARY = (
    "Вова зовёт всех к себе на дачу в субботу 10 окт: Тимур берёт мясо, Лёша сможет только после 16:00, "
    "Вова везёт мангал (9 окт 15:12).\n\n"
    "Обсуждали трейлер «Ведьмака», Вове не нравится актёр (8 окт 16:06).\n\n"
    "Тимур жалуется на нового начальника, Лёша советует не спорить (7 окт 20:40)."
)
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"

FILTER_SYSTEM = "Ты фильтр для чат-бота, который общается в чате друзей как обычный участник. …"
FILTER_PROMPT = ("Текущий разговор (формат «что ответил → кому ответил»):\n15:02 Вова: пацаны, в субботу ко мне на дачу?\n…\n\n"
                 "Необработанные сообщения:\n15:20 Тимур: я наверное не смогу, у меня в унике опять сессию перенесли\n"
                 "15:21 Вова: да забей на них → Тимур: я наверное не смогу, у меня в...")


def answered_cycle() -> CycleView:
    """Полный цикл с ответом бота."""
    return CycleView(
        at=at(20.6), trigger="пауза 17 с", status="ok", cost_usd=0.0070, tokens=6100,
        messages=CHAT, new_ids={"210", "211"}, summary=SUMMARY,
        filter=AgentRun(HAIKU, 0.7, 0.0002), passed=True,
        queries_agent=AgentRun(HAIKU, 0.9, 0.0002),
        queries=["университет, в котором учится Тимур", "сессия у Тимура", "Колобок — кличка", "планы на субботу"],
        facts=["Тимур учится в МГУ на мехмате", "Тимур в июне завалил сессию по матану",
               "Колобок — так в чате зовут Вову", "У Вовы дача под Звенигородом", "Лёша работает по субботам до 16:00"],
        responder=AgentRun(SONNET, 2.1, 0.0066),
        actions=[
            ActionView("answer", "а на чём перенесли? на матан опять?", CHAT[7]),
            ActionView("react", "🤔", CHAT[8]),
            ActionView("remember", "«Тимур, скорее всего, не поедет на дачу 10 окт»"),
        ],
        calls=[
            CallView("filter", HAIKU, FILTER_SYSTEM, FILTER_PROMPT, '{"decision": "pass"}'),
            CallView("queries", HAIKU, "Ты составляешь запросы к долгой памяти чат-бота… ", FILTER_PROMPT,
                     '{"queries": ["университет, в котором учится Тимур", "сессия у Тимура", "Колобок — кличка", "планы на субботу"]}'),
            CallView("responder", SONNET, "Ты участник чата друзей в Telegram. …",
                     "Память о чате:\n" + SUMMARY + "\n\nСейчас: пт, 9 окт 15:20\n\nИзвестные факты (с id):\n[f12] Тимур учится в МГУ на мехмате\n…",
                     '{"actions": [{"action": "answer", "id": "210", "text": "а на чём перенесли? на матан опять?"}, …]}'),
        ],
    )


def silent_cycle(minute: float, trigger: str, new_from: int = 7) -> CycleView:
    return CycleView(
        at=at(minute), trigger=trigger, status="silent", cost_usd=0.0002, tokens=1300,
        messages=CHAT[:new_from + 1], new_ids={CHAT[new_from].id}, summary=SUMMARY,
        filter=AgentRun(HAIKU, 0.6, 0.0002), passed=False,
        calls=[CallView("filter", HAIKU, FILTER_SYSTEM, FILTER_PROMPT, '{"decision": "skip"}')],
    )


def memory_cycle() -> CycleView:
    c = silent_cycle(12.1, "пауза 17 с", new_from=4)
    c.cost_usd, c.tokens = 0.0010, 3900
    c.memory = AgentRun(HAIKU, 2.4, 0.0008)
    c.memory_reason = "в текущем разговоре 41 сообщение"
    c.memory_description = "закреплённое сдвинуто на 27 сообщений · память 212 слов"
    return c


def error_cycle() -> CycleView:
    c = silent_cycle(7.5, "пауза 17 с", new_from=2)
    c.status, c.passed = "error", None
    c.filter = AgentRun(HAIKU, 30.1, 0.0, error="ошибка API: APITimeoutError: Request timed out.")
    return c


def running_cycle() -> CycleView:
    return CycleView(
        at=at(23.2), trigger="15 подряд", status="running",
        messages=CHAT, new_ids={"211"}, summary=SUMMARY,
        filter=AgentRun(HAIKU, 0.6, 0.0002), passed=True,
        queries_agent=AgentRun(HAIKU, running=True),
    )


def mock_cycles() -> list[CycleView]:
    older = []
    kinds = ["пауза 17 с", "15 подряд", "пауза 17 с", "после тишины 35 мин", "пауза 17 с"]
    for i in range(22):
        minute = -60 + i * 2.5
        if i % 5 == 2:
            c = answered_cycle()
            c.at, c.trigger, c.cost_usd = at(minute), kinds[i % 5], 0.0058 + i / 10000
        else:
            c = silent_cycle(minute, kinds[i % 5])
        older.append(c)
    return older + [
        silent_cycle(3.9, "после тишины 2 ч", new_from=0),
        silent_cycle(5.2, "пауза 17 с", new_from=1),
        error_cycle(),
        silent_cycle(9.8, "после тишины 40 мин", new_from=3),
        memory_cycle(),
        silent_cycle(14.7, "15 подряд", new_from=5),
        silent_cycle(18.0, "пауза 17 с", new_from=6),
        answered_cycle(),
        running_cycle(),
    ]


def main() -> None:
    set_timezone("Europe/Chisinau")
    session = SessionView(started=datetime.now(UTC) - timedelta(minutes=83), now_step="агент-долгая-память · claude-haiku-5-5")
    PanelApp(mock_cycles(), session).run()


if __name__ == "__main__":
    main()
