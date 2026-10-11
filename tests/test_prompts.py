"""Промпты в файлах: чтение, подстановки, проверка перед сохранением."""

import string

import pytest

from tgbot import prompts
from tgbot.config import AGENTS


def test_every_agent_has_its_prompt_files():
    assert set(prompts.AGENTS) == set(AGENTS)
    assert set(prompts.FIELDS) == {(agent, kind) for agent in AGENTS for kind in prompts.KINDS}  # у каждого два текста
    for (agent, kind), fields in prompts.FIELDS.items():
        text = prompts.text(agent, kind)
        assert text and text == text.strip("\n"), (agent, kind)
        found = {name for _, name, _, _ in string.Formatter().parse(text) if name is not None}
        assert found == set(fields), (agent, kind)  # в файле ровно те подстановки, которые вставляет код
        assert prompts.check(agent, kind, text) is None


def test_render_fills_placeholders():
    text = prompts.render("chat_memory", "system", keep=15, words=300)
    assert "не больше 15 сообщений" in text and "не больше 300 слов" in text and "{keep}" not in text


def test_check_explains_what_is_wrong():
    ok = prompts.text("filter", "prompt")
    assert prompts.check("filter", "prompt", ok + "\nещё строка") is None
    assert prompts.check("filter", "prompt", "  \n") == "промпт пустой"
    assert prompts.check("filter", "prompt", ok.replace("{new}", "")) == "потеряна подстановка: {new}"
    assert prompts.check("filter", "prompt", ok + " {facts}").startswith("лишняя подстановка: {facts}")
    assert prompts.check("filter", "prompt", ok + " {").startswith("непарная фигурная скобка")
    assert prompts.check("filter", "prompt", ok + ' {{"decision": "pass"}}') is None  # обычные скобки пишутся дважды


def test_save_writes_only_valid_text(prompts_dir):
    prompts.save("filter", "system", "Ты фильтр.\n\n")
    assert prompts.text("filter", "system") == "Ты фильтр."
    assert (prompts_dir / "filter.system.txt").read_text(encoding="utf-8") == "Ты фильтр.\n"
    with pytest.raises(ValueError, match="потеряна подстановка"):
        prompts.save("chat_memory", "system", "без лимитов")
    assert "{keep}" in prompts.text("chat_memory", "system")  # файл не тронут


def test_render_parts_splits_after_the_summary_paragraph(prompts_dir):
    parts = prompts.render_parts("responder", "prompt", after="summary", summary="тема 1\n\nтема 2", now="сейчас",
                                 facts="(нет)", messages="…", new="…")
    assert parts[0] == "Память о чате:\nтема 1\n\nтема 2"  # пустые строки внутри памяти границу не двигают
    assert parts[1].startswith("Сейчас: сейчас\n\nИзвестные факты:\n(нет)")
    # если после абзаца с {summary} ничего нет, часть одна
    prompts.save("responder", "prompt", "{now} {facts} {messages} {new}\n\nПамять о чате:\n{summary}")
    assert len(prompts.render_parts("responder", "prompt", after="summary", summary="с", now="н", facts="ф",
                                    messages="м", new="н")) == 1
