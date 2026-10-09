"""Общие фикстуры."""

import pytest

from tgbot.agents.common import set_timezone


@pytest.fixture
def tz():
    """Часовой пояс чата для теста: tz("Europe/Chisinau"). После теста возвращается UTC."""
    yield set_timezone
    set_timezone("UTC")
