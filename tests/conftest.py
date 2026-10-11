"""Общие фикстуры."""

import pytest

from tgbot.agents.common import set_timezone


@pytest.fixture
def tz():
    """Часовой пояс чата для теста: tz("Europe/Chisinau"). После теста возвращается UTC."""
    yield set_timezone
    set_timezone("UTC")


@pytest.fixture
def prompts_dir(tmp_path, monkeypatch):
    """Копия папки с промптами: тест может их править, не трогая файлы репозитория."""
    import shutil

    from tgbot import prompts

    copy = tmp_path / "prompts"
    shutil.copytree(prompts.DIR, copy, ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    monkeypatch.setattr(prompts, "DIR", copy)
    return copy
