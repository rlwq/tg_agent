"""Промпты агентов. Тексты лежат файлами в этой папке: <агент>.<вид>.txt, по одному на промпт.

Файл читается при каждом вызове агента, поэтому правка — руками или во вкладке «Промпты» панели —
действует со следующего цикла, без перезапуска. Вид: system — системный промпт (роль и правила),
prompt — промпт с данными.

В тексте стоят подстановки вида {messages}: на их место код вставляет данные. Набор подстановок у каждого
промпта свой (FIELDS); save не даст сохранить текст, где подстановка потеряна, лишняя или сломаны скобки.
Фигурная скобка как обычный символ пишется дважды: {{ и }}.
"""

from __future__ import annotations

import string
from pathlib import Path

DIR = Path(__file__).parent

# (агент, вид) → подстановки, которые код вставляет в текст. Порядок агентов — как в цикле
FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("vision", "system"): (),
    ("vision", "prompt"): ("summary", "messages", "message"),
    ("filter", "system"): (),
    ("filter", "prompt"): ("messages", "new"),
    ("chat_memory", "system"): ("keep", "words"),
    ("chat_memory", "prompt"): ("now", "summary", "messages"),
    ("associations", "system"): (),
    ("associations", "prompt"): ("summary", "messages", "new"),
    ("chronicler", "system"): (),
    ("chronicler", "prompt"): ("now", "facts", "summary", "messages", "new"),
    ("responder", "system"): ("reactions",),
    ("responder", "prompt"): ("summary", "now", "facts", "messages", "new"),
}
KINDS = {"system": "системный промпт", "prompt": "промпт"}  # как вид называется в панели
AGENTS = tuple(dict.fromkeys(agent for agent, _ in FIELDS))


def path(agent: str, kind: str) -> Path:
    return DIR / f"{agent}.{kind}.txt"


def text(agent: str, kind: str) -> str:
    """Текст промпта из файла, как есть (с подстановками)."""
    return path(agent, kind).read_text(encoding="utf-8").strip("\n")


def render(agent: str, kind: str, **values: object) -> str:
    """Промпт с подставленными данными."""
    return text(agent, kind).format(**values)


def render_parts(agent: str, kind: str, after: str, **values: object) -> list[str]:
    """Промпт двумя частями для кеша: до конца абзаца с подстановкой {after} и всё остальное.
    Первая часть меняется редко и кешируется вместе с системным промптом. Если после этого абзаца
    в тексте ничего нет, часть одна."""
    template = text(agent, kind)
    mark = template.find("{" + after + "}")
    cut = template.find("\n\n", mark) if mark >= 0 else -1
    pieces = [template] if cut < 0 else [template[:cut], template[cut + 2:]]
    return [piece.format(**values) for piece in pieces]


def check(agent: str, kind: str, new: str) -> str | None:
    """Почему текст нельзя сохранить (словами), или None, если всё на месте."""
    if not new.strip():
        return "промпт пустой"
    try:
        found = {name for _, name, _, _ in string.Formatter().parse(new) if name is not None}
    except ValueError:
        return "непарная фигурная скобка: обычная скобка пишется дважды, {{ или }}"
    need = set(FIELDS[agent, kind])
    if lost := [f for f in FIELDS[agent, kind] if f not in found]:
        return "потеряна подстановка: " + ", ".join("{" + f + "}" for f in lost)
    if extra := sorted(found - need):
        return ("лишняя подстановка: " + ", ".join("{" + f + "}" for f in extra)
                + ". Обычная фигурная скобка пишется дважды: {{ и }}")
    return None


def save(agent: str, kind: str, new: str) -> None:
    """Проверяет и пишет текст в файл. ValueError с причиной, если текст не прошёл check."""
    if error := check(agent, kind, new):
        raise ValueError(error)
    path(agent, kind).write_text(new.strip("\n") + "\n", encoding="utf-8")
