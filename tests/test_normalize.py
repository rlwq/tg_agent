"""Разовая нормализация памяти: пачки похожих фактов, запись изменений, режим без записи."""

from tests.fakes import FakeLLM
from tgbot.config import Settings
from tgbot.memory.long_term import HashEmbedder, LongTermMemory
from tgbot.normalize import batches, normalize
from tgbot.storage import Store

COMPOUND = "Дима Смыковский (жопа) учится в UTM, как Алексей"


def make(*texts):
    s = Settings(duplicate_threshold=0.999)
    ltm = LongTermMemory(Store(":memory:"), HashEmbedder(), s)
    for t in texts:
        ltm.add(t)
    return ltm


def test_batches_cover_all_facts_once():
    ltm = make(COMPOUND, "Алексей учится в UTM", "У Вовы дача", "Вова любит шашлык", "Тимур болеет за ЦСКА")
    groups = batches(ltm, 2)
    ids = [f.id for g in groups for f in g]
    assert sorted(ids) == ["f1", "f2", "f3", "f4", "f5"] and len(ids) == len(set(ids))
    assert all(len(g) <= 2 for g in groups)
    assert [f.id for f in batches(ltm, 20)[0]][0] == "f1" and len(batches(ltm, 20)) == 1


async def test_normalize_splits_compound_fact(capsys):
    ltm = make(COMPOUND, "Алексей учится в UTM")
    llm = FakeLLM({"chronicler": [{"changes": [
        {"action": "update", "fact": 1, "text": "У Димы Смыковского кличка Жопа"},
        {"action": "add", "fact": 0, "text": "Дима Смыковский учится в UTM"},
        {"action": "add", "fact": 0, "text": "Дима Смыковский и Алексей учатся вместе"},
    ]}]}, strict=True)
    await normalize(ltm, llm, "haiku", 20, dry_run=False)
    assert sorted(f.text for f, _ in ltm.store.all_facts()) == [
        "Алексей учится в UTM", "Дима Смыковский и Алексей учатся вместе",
        "Дима Смыковский учится в UTM", "У Димы Смыковского кличка Жопа",
    ]
    prompt = llm.calls[0]["prompt"]
    assert f"1. {COMPOUND}" in prompt and prompt.endswith("Необработанные сообщения:\n(сообщений нет)")
    out = capsys.readouterr().out
    assert "пачка 1 из 1" in out and "+ «Дима Смыковский учится в UTM»" in out


async def test_dry_run_writes_nothing(capsys):
    ltm = make(COMPOUND)
    llm = FakeLLM({"chronicler": [{"changes": [{"action": "delete", "fact": 1, "text": ""}]}]})
    await normalize(ltm, llm, "haiku", 20, dry_run=True)
    assert [f.text for f, _ in ltm.store.all_facts()] == [COMPOUND]
    assert f"− «{COMPOUND}»" in capsys.readouterr().out


async def test_failed_batch_is_skipped(capsys):
    ltm = make(COMPOUND)
    await normalize(ltm, FakeLLM({"chronicler": [RuntimeError("500")]}), "haiku", 20, dry_run=False)
    assert "ОШИБКА · ошибка API: RuntimeError: 500 · пачка пропущена" in capsys.readouterr().out
    assert len(ltm.store.all_facts()) == 1
