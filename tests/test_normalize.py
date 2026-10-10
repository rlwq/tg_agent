"""Разовая нормализация памяти: пачки похожих фактов, запись изменений, режим без записи."""

from tests.fakes import FakeLLM
from tgbot.config import Settings
from tgbot.memory.world import HashEmbedder, WorldMemory
from tgbot.normalize import batches, normalize
from tgbot.storage import Store

COMPOUND = "Ефим Котов (пончик) учится в НГУ, как Игнат"


def make(*texts):
    s = Settings(duplicate_threshold=0.999)
    world_memory = WorldMemory(Store(":memory:"), HashEmbedder(), s)
    for t in texts:
        world_memory.add(t)
    return world_memory


def test_batches_cover_all_facts_once():
    world_memory = make(COMPOUND, "Игнат учится в НГУ", "У Вовы дача", "Вова любит шашлык", "Тимур болеет за ЦСКА")
    groups = batches(world_memory, 2)
    ids = [f.id for g in groups for f in g]
    assert sorted(ids) == ["f1", "f2", "f3", "f4", "f5"] and len(ids) == len(set(ids))
    assert all(len(g) <= 2 for g in groups)
    assert [f.id for f in batches(world_memory, 20)[0]][0] == "f1" and len(batches(world_memory, 20)) == 1


async def test_normalize_splits_compound_fact(capsys):
    world_memory = make(COMPOUND, "Игнат учится в НГУ")
    llm = FakeLLM({"chronicler": [{"changes": [
        {"action": "update", "fact": 1, "text": "У Ефима Котова кличка Пончик"},
        {"action": "add", "fact": 0, "text": "Ефим Котов учится в НГУ"},
        {"action": "add", "fact": 0, "text": "Ефим Котов и Игнат учатся вместе"},
    ]}]}, strict=True)
    await normalize(world_memory, llm, "haiku", 20, dry_run=False)
    assert sorted(f.text for f, _ in world_memory.store.all_facts()) == [
        "Ефим Котов и Игнат учатся вместе", "Ефим Котов учится в НГУ",
        "Игнат учится в НГУ", "У Ефима Котова кличка Пончик",
    ]
    prompt = llm.calls[0]["prompt"]
    assert f"1. {COMPOUND}" in prompt and prompt.endswith("Необработанные сообщения:\n(сообщений нет)")
    out = capsys.readouterr().out
    assert "пачка 1 из 1" in out and "+ «Ефим Котов учится в НГУ»" in out


async def test_dry_run_writes_nothing(capsys):
    world_memory = make(COMPOUND)
    llm = FakeLLM({"chronicler": [{"changes": [{"action": "delete", "fact": 1, "text": ""}]}]})
    await normalize(world_memory, llm, "haiku", 20, dry_run=True)
    assert [f.text for f, _ in world_memory.store.all_facts()] == [COMPOUND]
    assert f"− «{COMPOUND}»" in capsys.readouterr().out


async def test_failed_batch_is_skipped(capsys):
    world_memory = make(COMPOUND)
    await normalize(world_memory, FakeLLM({"chronicler": [RuntimeError("500")]}), "haiku", 20, dry_run=False)
    assert "ОШИБКА · ошибка API: RuntimeError: 500 · пачка пропущена" in capsys.readouterr().out
    assert len(world_memory.store.all_facts()) == 1
