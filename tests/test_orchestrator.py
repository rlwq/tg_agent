"""Цикл целиком: фейковые LLM и чат, настоящие хранилище, память и логи."""

import asyncio
import json
import re
from datetime import UTC, datetime, timedelta

from tgbot.config import Settings
from tgbot.memory.world import HashEmbedder, WorldMemory
from tgbot.memory.short_term import ShortTermMemory
from tgbot.models import Message, Trigger, TriggerKind
from tgbot.orchestrator import Orchestrator
from tgbot.storage import Store
from tests.fakes import FakeLLM

T0 = datetime(2026, 10, 8, 18, 40, tzinfo=UTC)


class FakeChat:
    def __init__(self, fail: bool = False):
        self.sent: list[tuple] = []
        self.fail = fail
        self._id = 1000

    async def answer(self, reply_to, text):
        return self._send("answer", text, reply_to)

    async def message(self, text):
        return self._send("message", text, None)

    async def typing(self):
        self.typed = getattr(self, "typed", 0) + 1

    async def photo(self, file_id):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self.photos = [*getattr(self, "photos", []), file_id]
        return f"JPEG:{file_id}".encode()

    async def react(self, msg_id, emoji):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self.sent.append(("react", emoji, msg_id))

    def _send(self, kind, text, reply_to):
        if self.fail:
            raise RuntimeError("сеть отвалилась")
        self._id += 1
        self.sent.append((kind, text, reply_to))
        return Message(str(self._id), "Бот", text, T0, reply_to=reply_to, is_bot=True)


def make(tmp_path, llm, chat=None, **settings):
    s = Settings(**settings)
    store = Store(":memory:")
    for i, (who, text) in enumerate([
        ("Вова", "сегодня матч Спартак ЦСКА"),
        ("Тимур", "ЦСКА порвёт"),
        ("Вова", "бот, кто выиграет?"),
    ]):
        store.add_message(Message(str(i + 1), who, text, T0 + timedelta(seconds=i)))
    world_memory = WorldMemory(store, HashEmbedder(), s)
    world_memory.add("Вова болеет за Спартак")
    world_memory.add("Тимур болеет за ЦСКА")
    orch = Orchestrator(s, store, ShortTermMemory(store, s), world_memory, llm, chat or FakeChat(), tmp_path)
    return orch, store, world_memory


def trig(kind=TriggerKind.BURST_PAUSE, chain_start_id="1"):
    return Trigger(kind, T0 + timedelta(seconds=20), chain_start_id=chain_start_id, chain_len=3, pause_s=17)


def act(action, id="", text=""):
    return {"action": action, "id": id, "text": text}


def body(block):
    """Строки блока без заголовка и «итого»."""
    return block.splitlines()[1:-1]


def of(llm, step, i=-1):
    """Вызов шага: шаги одного цикла идут параллельно, порядок вызовов между ними не важен."""
    return [c for c in llm.calls if c["step"] == step][i]


def ch(action, fact=0, text=""):
    return {"action": action, "fact": fact, "text": text}


NOTHING = {"changes": []}  # летописцу записывать нечего


def no_new(store, last="3"):
    """Все сообщения уже обработаны прошлым циклом."""
    store.set_state("last_seen_id", last)


def details(tmp_path, n=1):
    return json.loads((tmp_path / "details" / f"{n}.json").read_text(encoding="utf-8"))


PASS = {"decision": "pass"}
SKIP = {"decision": "skip"}


# ---------- полный цикл ----------


async def test_full_cycle(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "associations": [{"queries": ["Вова", "ЦСКА"]}],
        "responder": [{"actions": [
            act("react", "2", "🤔"),
            act("answer", "3", "Ставлю на ничью"),
            act("answer", "999", "ещё"),
            act("react", "1001", "👍"),
        ]}],
        "chronicler": [{"changes": [ch("add", text="Вова спорит с Тимуром о матчах")]}],
    }, strict=True)
    chat = FakeChat()
    orch, store, world_memory = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())

    # агент памяти о чате не запускался: порог не достигнут; фильтр и запросы, потом ответчик и летописец
    assert sorted(llm.steps()[:2]) == ["associations", "filter"] and sorted(llm.steps()[2:]) == ["chronicler", "responder"]
    assert of(llm, "responder")["model"] == "claude-opus-5-5" and of(llm, "chronicler")["model"] == "claude-haiku-5-5"
    assert chat.sent == [("react", "🤔", "2"), ("answer", "Ставлю на ничью", "3"), ("react", "👍", "1001")]
    assert store.get_message("1001").is_bot  # ответ бота попал в журнал
    assert any(f.text == "Вова спорит с Тимуром о матчах" for f in world_memory.search("спорит матч"))

    lines = body(block)
    assert lines[2].startswith("поиск        2 факта: ")  # порядок найденного не важен
    lines[2] = "поиск"
    assert lines == [
        "фильтр       дальше",
        "запросы      «Вова», «ЦСКА»",
        "поиск",
        "ответчик     react 🤔 → Тимур «ЦСКА порвёт»",
        "             answer → Вова «бот, кто выиграет?»",
        "             «Ставлю на ничью»",
        "             поправка: answer: сообщение 999 не найдено",
        "             react 👍 → Бот «Ставлю на ничью»",
        "летописец    + «Вова спорит с Тимуром о матчах»",
    ]
    assert re.fullmatch(r"итого        \d+\.\d с · \S+ токенов · \$\d+\.\d+ · подробно: details/1\.json",
                        block.splitlines()[-1])

    d = details(tmp_path)
    assert sorted(s["step"] for s in d["steps"]) == ["associations", "chronicler", "filter", "responder"]
    assert d["data"]["search"]["queries"] == ["Вова", "ЦСКА"]
    assert {f["id"] for f in d["data"]["search"]["found"]} == {"f1", "f2"}
    assert d["cost_usd"] > 0

    # ответчик видит найденные факты, память о чате отдельной (кешируемой) частью и все сообщения как новые
    parts = of(llm, "responder")["parts"]
    assert parts[0] == "Память о чате:\n(пусто)"
    assert "- Вова болеет за Спартак" in parts[1] and "- Тимур болеет за ЦСКА" in parts[1]
    assert parts[1].split("Необработанные сообщения:\n")[1].count("\n[") == 3  # все 3 сообщения
    # летописец видит те же найденные факты, пронумерованными
    prompt = of(llm, "chronicler")["prompt"]
    assert "Найденные факты:\n1. " in prompt and "2. " in prompt and "[f1]" not in prompt


async def test_silent_responder(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert "ответчик     молчим" in block and "летописец    ничего нового" in block
    assert chat.sent == []


async def test_chat_memory_reaches_associations_and_chronicler(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, store, _ = make(tmp_path, llm)
    store.set_state("summary", "8 окт 12:00 — Договорились смотреть матч у Тимура.")
    await orch.run_cycle(trig())
    for step in ("associations", "chronicler", "responder"):
        assert "Память о чате:\n8 окт 12:00 — Договорились смотреть матч у Тимура." in of(llm, step)["prompt"], step


# ---------- зрение ----------


async def test_vision_describes_new_photo_once(tmp_path):
    llm = FakeLLM({"vision": [{"description": "Вова в шарфе Спартака"}], "filter": [SKIP, SKIP]})
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat)
    store.set_state("summary", "8 окт 12:00 — Ждут матч.")
    store.add_message(Message("4", "Вова", "[фото] готов", T0 + timedelta(seconds=3), photo="file-4"))
    block = await orch.run_cycle(trig())

    assert llm.steps() == ["vision", "filter"] and chat.photos == ["file-4"]
    seen = of(llm, "vision")
    assert seen["images"] == [b"JPEG:file-4"]
    assert "Память о чате:\n8 окт 12:00 — Ждут матч." in seen["prompt"] and "сегодня матч Спартак ЦСКА" in seen["prompt"]
    assert seen["prompt"].endswith("Сообщение с фото:\n18:40 Вова: [фото] готов")
    # описание встало в сообщение, и фильтр видит уже текст
    assert (store.get_message("4").text, store.get_message("4").photo) == ("[фото: Вова в шарфе Спартака] готов", None)
    assert "Вова: [фото: Вова в шарфе Спартака] готов" in of(llm, "filter")["prompt"]
    assert body(block)[0] == "зрение       Вова «Вова в шарфе Спартака»"
    assert "подробно: details/1.json" in block and details(tmp_path)["steps"][0]["step"] == "vision"

    await orch.run_cycle(trig())  # второй раз то же сообщение не описывается
    assert llm.steps().count("vision") == 1


async def test_vision_same_photo_in_new_message_is_described_again(tmp_path):
    # кеша по картинке нет: тот же файл в новом сообщении описывается заново, с новым контекстом
    llm = FakeLLM({"vision": [{"description": "кот"}, {"description": "тот же кот, теперь это мем"}], "filter": [SKIP, SKIP]})
    orch, store, _ = make(tmp_path, llm)
    store.add_message(Message("4", "Вова", "[фото]", T0 + timedelta(seconds=3), photo="same-file"))
    await orch.run_cycle(trig())
    store.add_message(Message("5", "Тимур", "[фото]", T0 + timedelta(seconds=9), photo="same-file"))
    await orch.run_cycle(trig())
    assert llm.steps().count("vision") == 2
    assert "Вова: [фото: кот]" in of(llm, "vision")["prompt"]  # второе описание видит разговор с первым
    assert store.get_message("5").text == "[фото: тот же кот, теперь это мем]"


async def test_vision_failure_leaves_photo_mark(tmp_path):
    llm = FakeLLM({"vision": [RuntimeError("500")], "filter": [SKIP, SKIP]})
    orch, store, _ = make(tmp_path, llm)
    store.add_message(Message("4", "Вова", "[фото]", T0 + timedelta(seconds=3), photo="file-4"))
    store.add_message(Message("5", "Тимур", "[фото]", T0 + timedelta(seconds=4), photo="file-5"))
    orch.chat.photo = fail_on("file-5", orch.chat.photo)
    block = await orch.run_cycle(trig())
    assert body(block)[:2] == [
        "зрение       ОШИБКА · Вова: ошибка API: RuntimeError: 500 · осталось «[фото]»",
        "             ОШИБКА · Тимур: фото не скачалось: RuntimeError: нет файла · осталось «[фото]»",
    ]
    assert [(store.get_message(i).text, store.get_message(i).photo) for i in "45"] == [("[фото]", None)] * 2
    assert "Вова: [фото]" in of(llm, "filter")["prompt"]  # цикл идёт дальше
    await orch.run_cycle(trig())
    assert llm.steps().count("vision") == 1  # повторных попыток нет


async def test_no_photo_no_vision_step(tmp_path):
    llm = FakeLLM({"filter": [SKIP]})
    orch, store, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert llm.steps() == ["filter"] and "зрение" not in block


def fail_on(bad, real):
    async def photo(file_id):
        if file_id == bad:
            raise RuntimeError("нет файла")
        return await real(file_id)
    return photo


# ---------- агент памяти о чате ----------


async def test_chat_memory_runs_by_threshold_and_filter_sees_uncut(tmp_path):
    llm = FakeLLM({
        "chat_memory": [{"new_pinned_id": "2", "summary": "8 окт 18:40 Вова сказал, что сегодня матч"}],
        "filter": [SKIP],
    })
    orch, store, _ = make(tmp_path, llm, memory_max_messages=2, memory_keep_messages=5, memory_max_words=100)
    block = await orch.run_cycle(trig(chain_start_id="3"))

    assert llm.steps() == ["chat_memory", "filter"]
    assert store.get_state("pinned_id") == "2"
    assert store.get_state("summary") == "8 окт 18:40 Вова сказал, что сегодня матч"
    assert "не больше 5 сообщений" in llm.calls[0]["system"] and "не больше 100 слов" in llm.calls[0]["system"]
    assert "Память:\n(пусто)" in llm.calls[0]["prompt"]
    assert "сегодня матч Спартак ЦСКА" in of(llm, "filter")["prompt"]  # фильтр видит разговор до сокращения
    assert body(block) == [
        "агент памяти о чате закреплённое сдвинуто на 1 сообщение · память 8 слов",
        "             повод: в текущем разговоре 3 сообщения",
        "фильтр       молчим",
    ]
    assert "подробно: details/1.json" in block  # с агентом памяти о чате цикл не сжимается до двух строк


async def test_chat_memory_clamped_to_chain_and_agents_see_uncut(tmp_path):
    llm = FakeLLM({
        "chat_memory": [{"new_pinned_id": "3", "summary": "Матч Спартак — ЦСКА"}],
        "filter": [PASS],
        "associations": [{"queries": ["матч"]}],
        "responder": [{"actions": []}],
        "chronicler": [NOTHING],
    })
    orch, store, _ = make(tmp_path, llm, memory_max_tokens=5)
    block = await orch.run_cycle(trig(chain_start_id="2"))
    assert store.get_state("pinned_id") == "2"
    assert "агент памяти о чате закреплённое сдвинуто на 1 сообщение · память 4 слова (прижато к началу свежей цепочки)" in block
    assert "повод: текущий разговор ≈" in block
    # агенты этого цикла видят память о чате и разговор как до сокращения, хотя агент памяти уже закончил
    assert of(llm, "responder")["parts"][0] == "Память о чате:\n(пусто)"
    for step in ("filter", "associations", "responder", "chronicler"):
        assert "сегодня матч Спартак ЦСКА" in of(llm, step)["prompt"], step
    assert store.get_state("summary") == "Матч Спартак — ЦСКА"  # следующий цикл увидит уже новую память


class SlowMemoryLLM(FakeLLM):
    """Агент памяти о чате не отвечает, пока его не отпустят (gate)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = asyncio.Event()

    async def _complete(self, step, *args):
        if step == "chat_memory":
            await self.gate.wait()
        return await super()._complete(step, *args)


async def test_chat_memory_does_not_block_pipeline(tmp_path):
    llm = SlowMemoryLLM({
        "chat_memory": [{"new_pinned_id": "3", "summary": "Матч Спартак — ЦСКА"}],
        "filter": [PASS, SKIP, SKIP],
        "associations": [{"queries": ["матч"]}],
        "responder": [{"actions": [act("react", "3", "👍")]}],
        "chronicler": [NOTHING],
    })
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat, memory_max_messages=2)

    orch.fire(trig(chain_start_id="3"))
    await orch._task  # пайплайн первого цикла закончил, агент памяти о чате ещё работает
    assert chat.sent == [("react", "👍", "3")]
    assert store.get_state("pinned_id") is None and not (tmp_path / "details" / "1.json").exists()

    orch.fire(trig())  # второй цикл идёт, не дожидаясь памяти, и второго агента памяти не запускает
    await orch._task
    assert "сегодня матч Спартак ЦСКА" in of(llm, "filter")["prompt"]
    assert "chat_memory" not in llm.steps() and (tmp_path / "details" / "2.json").exists()

    llm.gate.set()
    await orch.wait_idle()
    assert llm.steps().count("chat_memory") == 1 and store.get_state("pinned_id") == "3"
    first = details(tmp_path)
    assert first["readable"][1].startswith("агент памяти о чате закреплённое сдвинуто на 2 сообщения")
    assert [s["step"] for s in first["steps"]][-1] == "chat_memory"

    await orch.run_cycle(trig())  # третий цикл видит уже сокращённый разговор и новую память
    assert "сегодня матч Спартак ЦСКА" not in of(llm, "filter")["prompt"]


async def test_chat_memory_failure_keeps_going(tmp_path):
    llm = FakeLLM({
        "chat_memory": [RuntimeError("500")],
        "filter": [PASS],
        "associations": [{"queries": ["матч"]}],
        "responder": [{"actions": [act("react", "3", "👍")]}],
        "chronicler": [NOTHING],
    })
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat, memory_max_messages=2)
    block = await orch.run_cycle(trig())
    assert body(block)[0] == "агент памяти о чате ОШИБКА · ошибка API: RuntimeError: 500 · разговор не сокращён"
    assert store.get_state("pinned_id") is None
    assert chat.sent == [("react", "👍", "3")]
    assert "chat_memory" in [s["step"] for s in details(tmp_path)["steps"]]


# ---------- фильтр ----------


async def test_skip_is_two_lines(tmp_path):
    # skip: цикл окончен, бот ждёт новых сообщений — ни запросов, ни летописца
    llm = FakeLLM({"filter": [SKIP]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    lines = block.strip().splitlines()
    assert len(lines) == 2
    assert re.fullmatch(r"фильтр       молчим · \d+\.\d с · \$\d\.\d{4}", lines[1])
    assert llm.steps() == ["filter"]
    assert details(tmp_path)["steps"][0]["step"] == "filter"


async def test_pass_only_to_remember(tmp_path):
    # фильтр пропускает и ради запоминания: ответчик молчит, летописец пишет
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["Вова"]}], "responder": [{"actions": []}],
                   "chronicler": [{"changes": [ch("add", text="Вова смотрит матч сегодня")]}]})
    chat = FakeChat()
    orch, _, world_memory = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert llm.steps()[:2] == ["filter", "associations"] and sorted(llm.steps()[2:]) == ["chronicler", "responder"]
    assert body(block)[-2:] == ["ответчик     молчим", "летописец    + «Вова смотрит матч сегодня»"]
    assert chat.sent == [] and world_memory.search("смотрит матч")[0].text == "Вова смотрит матч сегодня"
    assert "запомнить надолго" in of(llm, "filter")["system"]


async def test_no_new_messages_no_chronicler(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [{"actions": []}]})
    orch, store, _ = make(tmp_path, llm)
    no_new(store)
    block = await orch.run_cycle(trig())
    assert llm.steps() == ["filter", "associations", "responder"]
    assert "летописец" not in block


async def test_filter_broken_json_twice_means_silence(tmp_path):
    llm = FakeLLM({"filter": ["{не json", "опять не json"]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert body(block)[0].startswith("фильтр       ОШИБКА · невалидный JSON")
    assert body(block)[0].endswith(" · молчим")
    assert chat.sent == [] and llm.steps() == ["filter", "filter"]
    assert len(details(tmp_path)["steps"]) == 2


# ---------- агент-ассоциаций и поиск ----------


async def test_queries_line_shows_three_and_count(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "associations": [{"queries": ["Вова", "Тимур", "Спартак", "ЦСКА", "матч"]}],
        "responder": [{"actions": []}],
        "chronicler": [NOTHING],
    })
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      «Вова», «Тимур», «Спартак», +2" in block


async def test_queries_failure_searches_only_authors(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [RuntimeError("500")], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      ОШИБКА · ошибка API: RuntimeError: 500 · ищем только по авторам" in block
    assert sorted(llm.steps()) == ["associations", "chronicler", "filter", "responder"]
    search = details(tmp_path)["data"]["search"]  # весь разговор запросом не идёт
    assert search["queries"] == [] and [q["query"] for q in search["by_query"]] == ["автор: Вова", "автор: Тимур"]


async def test_empty_queries_search_only_authors(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["", "  "]}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, _, _ = make(tmp_path, llm)
    block = await orch.run_cycle(trig())
    assert "запросы      нечего искать" in block
    search = details(tmp_path)["data"]["search"]  # агент решил, что искать нечего: весь разговор запросом не идёт
    assert search["queries"] == [] and [q["query"] for q in search["by_query"]] == ["автор: Вова", "автор: Тимур"]


async def test_search_per_query_dedup_and_cap(tmp_path):
    llm = FakeLLM({
        "filter": [PASS, PASS],
        "associations": [{"queries": ["Вова Спартак", "Тимур ЦСКА", "болеет"]}, {"queries": ["Тимур ЦСКА", "Вова Спартак"]}],
        "responder": [{"actions": []}, {"actions": []}],
        "chronicler": [NOTHING, NOTHING],
    })
    orch, store, world_memory = make(tmp_path, llm, search_per_query_k=1, search_k=10)
    world_memory.add("Полина любит горные лыжи")
    await orch.run_cycle(trig())
    found = details(tmp_path, 1)["data"]["search"]["found"]
    assert [f["text"] for f in found][:2] == ["Вова болеет за Спартак", "Тимур болеет за ЦСКА"]
    assert len({f["id"] for f in found}) == len(found)  # без повторов

    orch.s.search_k = 1
    store.add_message(Message("4", "Тимур", "ну?", T0 + timedelta(seconds=5)))
    block = await orch.run_cycle(trig())
    assert "поиск        1 факт: «Тимур болеет за ЦСКА»" in block  # первый запрос — первым
    prompt = of(llm, "responder")["prompt"]
    assert "- Тимур болеет за ЦСКА" in prompt and "Вова болеет за Спартак" not in prompt


async def test_authors_of_new_messages_are_searched_first(tmp_path):
    # запросы агента про матч, но кто пишет — тоже должно найтись; бот автором не считается
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, store, world_memory = make(tmp_path, llm, search_per_query_k=1)
    world_memory.add("Тимур в Telegram — @timur")
    store.add_message(Message("4", "Бот", "ну-ну", T0 + timedelta(seconds=3), is_bot=True))
    await orch.run_cycle(trig())
    search = details(tmp_path)["data"]["search"]
    assert search["authors"] == ["Вова", "Тимур"] and search["queries"] == ["матч"]
    assert [q["query"] for q in search["by_query"]] == ["автор: Вова", "автор: Тимур", "матч"]
    assert "Тимур" in of(llm, "chronicler")["prompt"].split("Текущий разговор")[0]


async def test_search_same_fact_from_two_queries_goes_to_prompts_once(tmp_path):
    # один факт находят два запроса: в промпт он попадает один раз. Два разных факта с одинаковым
    # текстом остаются оба — такие дубли чистит летописец
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["Вова Спартак", "болеет за Спартак"]}],
                   "responder": [{"actions": []}], "chronicler": [NOTHING]})
    orch, store, world_memory = make(tmp_path, llm)
    store.add_fact("Тимур болеет за ЦСКА", HashEmbedder().embed(["Тимур болеет за ЦСКА"])[0])
    await orch.run_cycle(trig())
    found = details(tmp_path)["data"]["search"]["found"]
    assert len({f["id"] for f in found}) == len(found) == 3
    for step in ("responder", "chronicler"):
        prompt = of(llm, step)["prompt"]
        assert prompt.count("Вова болеет за Спартак") == 1 and prompt.count("Тимур болеет за ЦСКА") == 2, step


async def test_search_nothing_found(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, store, world_memory = make(tmp_path, llm)
    world_memory.delete("f1")
    world_memory.delete("f2")
    block = await orch.run_cycle(trig())
    assert "поиск        ничего не найдено" in block
    assert "Известные факты:\n(нет)" in of(llm, "responder")["prompt"]
    assert "Найденные факты:\n(нет)" in of(llm, "chronicler")["prompt"]


# ---------- летописец и ответчик ----------


async def test_chronicler_changes_log(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "associations": [{"queries": ["Вова", "Тимур"]}],
        "responder": [{"actions": []}],
        "chronicler": [{"changes": [
            ch("add", text="Вова болеет за Спартака"),  # почти дубль f1 → замена
            ch("update", 2, "Тимур болеет за ЦСКА с детства"),
            ch("delete", 1),
            ch("update", 5, "нет такого"),
            ch("add", text="Марина печёт торты по выходным"),
        ]}],
    })
    orch, store, world_memory = make(tmp_path, llm, duplicate_threshold=0.9)  # шкала фейковых эмбеддингов своя
    block = await orch.run_cycle(trig())
    assert "1. Вова болеет за Спартак\n2. Тимур болеет за ЦСКА" in of(llm, "chronicler")["prompt"]
    assert body(block)[4:] == [
        "летописец    ~ «Вова болеет за Спартака» (было «Вова болеет за Спартак»)",
        "             ~ «Тимур болеет за ЦСКА с детства» (было «Тимур болеет за ЦСКА»)",
        "             − «Вова болеет за Спартак»",
        "             поправка: update: факта 5 нет в списке",
        "             + «Марина печёт торты по выходным»",
    ]
    assert [f.text for f, _ in store.all_facts()] == ["Тимур болеет за ЦСКА с детства", "Марина печёт торты по выходным"]


async def test_chronicler_noops_are_silent(tmp_path):
    # повторная запись того, что уже есть (даже если поиск этого не нашёл), и update тем же текстом — не изменения
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["Спартак"]}], "responder": [{"actions": []}],
                   "chronicler": [{"changes": [
                       ch("add", text="Марина печёт торты"),  # уже есть слово в слово, но не найден
                       ch("update", 1, "Вова болеет за Спартак"),  # тот же текст
                       ch("add", text="Марина живёт в Кишинёве"),
                   ]}]})
    orch, store, world_memory = make(tmp_path, llm, search_per_query_k=1, search_k=1)
    world_memory.add("Марина печёт торты")
    block = await orch.run_cycle(trig())
    assert "Марина" not in of(llm, "chronicler")["prompt"].split("Текущий разговор")[0]  # только найденное
    assert body(block)[-1] == "летописец    + «Марина живёт в Кишинёве»"
    assert len(store.all_facts()) == 4


async def test_chronicler_error_does_not_stop_answer(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}],
                   "responder": [{"actions": [act("answer", "3", "ничья")]}], "chronicler": [RuntimeError("500")]})
    chat = FakeChat()
    orch, store, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert chat.sent == [("answer", "ничья", "3")]
    assert body(block)[-1] == "летописец    ОШИБКА · ошибка API: RuntimeError: 500 · память не изменена"
    assert len(store.all_facts()) == 2


async def test_send_error_is_logged_and_rest_runs(tmp_path):
    llm = FakeLLM({
        "filter": [PASS],
        "associations": [{"queries": ["матч"]}],
        "responder": [{"actions": [act("message", text="привет"), act("react", "3", "👍")]}],
        "chronicler": [{"changes": [ch("add", text="Вова ждёт матча")]}],
    })
    orch, store, world_memory = make(tmp_path, llm, FakeChat(fail=True))
    block = await orch.run_cycle(trig())
    assert body(block)[3:] == [
        "ответчик     молчим",
        "отправка     ОШИБКА · message: RuntimeError: сеть отвалилась",
        "             ОШИБКА · react: RuntimeError: сеть отвалилась",
        "летописец    + «Вова ждёт матча»",
    ]
    assert store.get_message("1001") is None


async def test_responder_api_error(tmp_path):
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": ["матч"]}], "responder": [RuntimeError("500")],
                   "chronicler": [NOTHING]})
    chat = FakeChat()
    orch, _, _ = make(tmp_path, llm, chat)
    block = await orch.run_cycle(trig())
    assert body(block)[-2:] == ["ответчик     ОШИБКА · ошибка API: RuntimeError: 500 · молчим", "летописец    ничего нового"]
    assert chat.sent == []
    assert next(s for s in details(tmp_path)["steps"] if s["step"] == "responder")["error"].startswith("ошибка API")


# ---------- несколько циклов ----------


async def test_triggers_during_cycle_merge_into_one_rerun(tmp_path):
    gate = asyncio.Event()

    class SlowLLM(FakeLLM):
        async def _complete(self, *a, **kw):
            if a[0] == "filter" and len(self.calls) == 0:
                await gate.wait()
            return await super()._complete(*a, **kw)

    llm = SlowLLM({"filter": [SKIP, SKIP, SKIP], "associations": [{"queries": []}], "chronicler": [NOTHING]})
    orch, store, _ = make(tmp_path, llm)
    orch.fire(trig())
    await asyncio.sleep(0)
    orch.fire(trig(TriggerKind.BURST_N))
    orch.fire(trig(TriggerKind.AFTER_SILENCE))
    gate.set()
    await orch.wait_idle()
    assert llm.steps().count("filter") == 2  # три триггера → цикл и один перезапуск
    assert store.get_state("cycle_n") == 2
    assert "триггер: первое сообщение после молчания" in (tmp_path / "readable.log").read_text(encoding="utf-8")  # вид — последнего


def test_merge_triggers():
    a = Trigger(TriggerKind.AFTER_SILENCE, T0, chain_start_id="5", chain_len=2)
    b = Trigger(TriggerKind.BURST_N, T0, chain_start_id="7", chain_len=15)
    m = Orchestrator._merge(a, b)
    assert m.kind == TriggerKind.BURST_N and m.chain_start_id == "5" and m.chain_len == 17
    assert Orchestrator._merge(None, b) is b
    m = Orchestrator._merge(Trigger(TriggerKind.BURST_PAUSE, T0), b)
    assert m.kind == TriggerKind.BURST_N and m.chain_start_id == "7"


async def test_filter_sees_only_new_messages_as_unprocessed(tmp_path):
    llm = FakeLLM({"filter": [SKIP, SKIP, SKIP]})
    orch, store, _ = make(tmp_path, llm)
    await orch.run_cycle(trig())
    assert store.get_state("last_seen_id") == "3"
    store.add_message(Message("4", "Тимур", "ставлю на ЦСКА", T0 + timedelta(seconds=10), reply_to="3"))
    await orch.run_cycle(trig())
    await orch.run_cycle(trig())

    first = of(llm, "filter", 0)["prompt"].split("Необработанные сообщения:\n")[1]
    current, new = of(llm, "filter", 1)["prompt"].split("Необработанные сообщения:\n")
    assert "бот, кто выиграет?" in first  # в первом цикле все сообщения необработанные
    assert "бот, кто выиграет?" in current and "ставлю на ЦСКА" not in current
    assert new == "| Вова: бот, кто выиграет?\n18:40 Тимур: ставлю на ЦСКА"
    assert of(llm, "filter", 2)["prompt"].endswith("Необработанные сообщения:\n(сообщений нет)")
    assert store.get_state("last_seen_id") == "4"


async def test_cycle_failure_is_contained(tmp_path):
    class BrokenStm(ShortTermMemory):
        def memory_reason(self):
            raise RuntimeError("база упала")

    llm = FakeLLM({"filter": [SKIP]})
    orch, store, _ = make(tmp_path, llm)
    orch.stm = BrokenStm(store, orch.s)
    orch.fire(trig())
    await orch.wait_idle()  # цикл упал целиком, но цикл-обработчик не падает
    assert llm.calls == [] and orch._running is False


async def test_bot_replies_are_not_unprocessed_next_cycle(tmp_path):
    # ответ бота пишется в журнал после подсчёта необработанных: следующий цикл не должен принять его за новое
    llm = FakeLLM({
        "filter": [PASS, SKIP],
        "associations": [{"queries": []}],
        "responder": [{"actions": [act("answer", "3", "Ставлю на ничью")]}],
        "chronicler": [NOTHING],
    })
    orch, store, _ = make(tmp_path, llm)
    await orch.run_cycle(trig())
    assert store.get_message("1001").is_bot
    await orch.run_cycle(trig())
    assert llm.steps()[-1] == "filter"  # во втором цикле новых сообщений людей нет
    second = llm.calls[-1]["prompt"]
    assert second.endswith("Необработанные сообщения:\n(сообщений нет)")
    assert "Бот: Ставлю на ничью" in second.split("Необработанные сообщения:")[0]  # но в разговоре виден


async def test_typing_while_responder_works(tmp_path):
    # фильтр одобрил — в чате «печатает…»; ответчик закончил — статус больше не обновляется
    chat = FakeChat()
    llm = FakeLLM({"filter": [PASS], "associations": [{"queries": []}], "responder": [{"actions": []}],
                   "chronicler": [NOTHING]})
    orch, _, _ = make(tmp_path, llm, chat)
    await orch.run_cycle(trig())
    assert chat.typed >= 1 and orch._typing is None


async def test_no_typing_when_filter_skips(tmp_path):
    chat = FakeChat()
    orch, _, _ = make(tmp_path, FakeLLM({"filter": [SKIP]}), chat)
    await orch.run_cycle(trig())
    assert getattr(chat, "typed", 0) == 0
