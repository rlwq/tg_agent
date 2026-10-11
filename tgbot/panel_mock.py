"""Макет панели на выдуманных данных, без бота и без модели: потыкать и решить, что поправить.

Запуск: uv run python -m tgbot.panel_mock
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from tgbot.agents.common import set_timezone
from tgbot.config import Settings
from tgbot.events import BotStarted
from tgbot.journal import ActionView, AgentRun, CallView, CycleView
from tgbot.models import Message
from tgbot.panel import PanelApp
from tgbot.storage import Store

NOW = datetime.now(UTC).replace(second=0, microsecond=0)
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"


def at(minutes: float) -> datetime:
    """Минуты относительно «сейчас»: −3 — три минуты назад."""
    return NOW + timedelta(minutes=minutes)


def msg(id: int, minute: float, author: str, text: str, reply_to: int | None = None, bot: bool = False) -> Message:
    return Message(str(id), "Бот" if bot else author, text, at(minute), str(reply_to) if reply_to else None, bot)


CHAT = [
    msg(195, -21, "Вова", "пацаны, в субботу ко мне на дачу?"),
    msg(196, -20, "Тимур", "я за"),
    msg(198, -18, "Лёша", "не знаю пока, могу работать"),
    msg(201, -13, "Вова", "мангал мой, мясо с кого-то"),
    msg(203, -11, "Тимур", "мясо возьму", reply_to=201),
    msg(205, -8, "Бот", "мясо без маринада не прощу", bot=True),
    msg(207, -5, "Лёша", "я после работы сразу к вам"),
    msg(210, -3, "Тимур", "я наверное не смогу, у меня в унике опять сессию перенесли"),
    msg(211, -2, "Вова", "да забей на них", reply_to=210),
    msg(213, -1, "Лёша", "колобок опять всех сливает"),
    msg(214, 0, "Вова", "бот, ну хоть ты приедешь?"),
]
SUMMARY = (
    "Вова зовёт всех к себе на дачу в субботу 10 окт: Тимур берёт мясо, Лёша сможет только после 16:00, "
    "Вова везёт мангал (9 окт 15:12).\n\n"
    "Обсуждали трейлер «Ведьмака», Вове не нравится актёр (8 окт 16:06).\n\n"
    "Тимур жалуется на нового начальника, Лёша советует не спорить (7 окт 20:40)."
)
FILTER_SYSTEM = ("Ты фильтр для чат-бота, который общается в чате друзей как обычный участник. "
                 "Сообщения бота подписаны «Бот».\n\ndecision:\n- \"pass\": боту есть что сказать …\n- \"skip\": повода нет …")
FILTER_PROMPT = ("Текущий разговор (строка с «|» над сообщением — то, на что оно отвечает):\n…\n\n"
                 "Необработанные сообщения:\nТимур: я наверное не смогу, у меня в унике опять сессию перенесли\n"
                 "Вова: да забей на них → Тимур: я наверное не смогу, у меня в...")


def ctx(upto: int, fresh: int) -> dict:
    ms = CHAT[:upto]
    return {"messages": ms, "new_ids": {m.id for m in ms[-fresh:]}, "summary": SUMMARY}


def answered(minute: float, trigger: str = "пауза 17 с") -> CycleView:
    return CycleView(
        at=at(minute), trigger=trigger, status="ok", duration_s=3.8, cost_usd=0.0070, tokens=6100, **ctx(9, 2),
        filter=AgentRun(HAIKU, 0.7, 0.0002), passed=True,
        associations=AgentRun(HAIKU, 0.9, 0.0002),
        tree=[
            ("университет, в котором учится Тимур", ["Тимур учится в МГУ на мехмате"]),
            ("сессия у Тимура", ["Тимур в июне завалил сессию по матану"]),
            ("Колобок — кличка", ["Колобок — так в чате зовут Вову"]),
            ("планы на субботу", ["У Вовы дача под Звенигородом", "Лёша работает по субботам до 16:00"]),
        ],
        responder=AgentRun(SONNET, 2.1, 0.0066),
        actions=[
            ActionView("answer", "а на чём перенесли? на матан опять?", CHAT[7]),
            ActionView("react", "🤔", CHAT[8]),
            ActionView("skipped", "react: реакции 👑 нет в Telegram"),
        ],
        chronicler=AgentRun(HAIKU, 0.8, 0.0003),
        changes=[ActionView("add", "У Вовы есть свой мангал")],
        calls=[
            CallView("filter", HAIKU, FILTER_SYSTEM, FILTER_PROMPT, '{"decision": "pass"}'),
            CallView("associations", HAIKU, "Ты составляешь запросы к памяти о мире чат-бота… ", FILTER_PROMPT,
                     '{"queries": ["университет, в котором учится Тимур", "сессия у Тимура", "Колобок — кличка", "планы на субботу"]}'),
            CallView("responder", SONNET, "Ты участник чата друзей в Telegram. …",
                     "Память о чате:\n" + SUMMARY + "\n\nСейчас: …\n\nИзвестные факты:\n- Тимур учится в МГУ на мехмате\n…",
                     '{"actions": [{"action": "answer", "id": "210", "text": "а на чём перенесли? на матан опять?"}, …]}'),
            CallView("chronicler", HAIKU, "Ты ведёшь память о мире чат-бота… ", "Сейчас: …\n\nНайденные факты:\n1. Тимур учится в МГУ на мехмате\n…",
                     '{"changes": [{"action": "add", "fact": 0, "text": "У Вовы есть свой мангал"}]}'),
        ],
    )


def silent(minute: float, trigger: str = "пауза 17 с", upto: int = 7) -> CycleView:
    return CycleView(
        at=at(minute), trigger=trigger, status="silent", duration_s=0.6, cost_usd=0.0002, tokens=1300, **ctx(upto, 1),
        filter=AgentRun(HAIKU, 0.6, 0.0002), passed=False,
        calls=[CallView("filter", HAIKU, FILTER_SYSTEM, FILTER_PROMPT, '{"decision": "skip"}')],
    )


def memory_cycle(minute: float) -> CycleView:
    c = silent(minute, upto=5)
    c.duration_s, c.cost_usd, c.tokens = 3.1, 0.0010, 3900
    c.memory = AgentRun(HAIKU, 2.4, 0.0008)
    c.memory_reason, c.memory_cut, c.memory_left, c.memory_words = "в текущем разговоре 41 сообщение", 27, 14, 212
    return c


def other_actions(minute: float) -> CycleView:
    c = answered(minute, "после тишины 40 мин")
    c.duration_s, c.cost_usd = 3.4, 0.0061
    c.tree = [("дача Вовы", ["У Вовы дача под Звенигородом", "Вова собирается на дачу в июле"]), ("мангал", [])]
    c.actions = [ActionView("message", "звенигород в субботу — святое. мангал хоть живой после прошлого раза?")]
    c.changes = [
        ActionView("update", "Вова зовёт всех на дачу в субботу 10 окт", old="Вова собирается на дачу в июле"),
        ActionView("delete", "Лёша работает по субботам до 16:00"),
    ]
    return c


def error_cycle(minute: float) -> CycleView:
    c = silent(minute, upto=3)
    c.status, c.passed, c.duration_s, c.cost_usd = "error", None, 30.1, 0.0
    c.filter = AgentRun(HAIKU, 30.1, 0.0, error="ошибка API: APITimeoutError: Request timed out.")
    return c


def running_cycle() -> CycleView:
    return CycleView(at=at(0), trigger="15 подряд", **ctx(11, 2),
                     filter=AgentRun(HAIKU, 0.6, 0.0002), passed=True, associations=AgentRun(HAIKU, running=True))


def mock_cycles() -> list[CycleView]:
    """От старых к новым: вчерашние, сегодняшние и идущий цикл."""
    yesterday = [silent(-24 * 60 + 60 * i, kind) if i % 3 else answered(-24 * 60 + 60 * i, kind)
                 for i, kind in enumerate(["после тишины 9 ч", "пауза 17 с", "15 подряд", "пауза 17 с", "пауза 17 с", "после тишины 3 ч"])]
    yesterday[3] = error_cycle(-24 * 60 + 180)
    today = []
    for i in range(14):
        minute = -120 + i * 7
        today.append(answered(minute) if i % 4 == 1 else silent(minute, ["пауза 17 с", "15 подряд", "после тишины 35 мин"][i % 3]))
    return yesterday + today + [
        error_cycle(-17), other_actions(-14), memory_cycle(-11), silent(-8, "15 подряд"),
        silent(-5), answered(-2), running_cycle(),
    ]


def main() -> None:
    set_timezone("Europe/Chisinau")
    info = BotStarted("Бот", "dacha_bot", -1001234567890,
                      {"vision": HAIKU, "filter": HAIKU, "chat_memory": HAIKU, "associations": HAIKU, "chronicler": HAIKU, "responder": SONNET}, 40)
    store = Store(":memory:")  # имена для вкладки «Админ»; база в памяти, настоящую макет не трогает
    store.set_name("vova", "Вова")
    PanelApp(mock_cycles(), info=info, now_step="агент-ассоциаций", conversation=14,
             settings=Settings(), store=store).run()  # без env_dir: в env/ макет ничего не пишет


if __name__ == "__main__":
    main()
