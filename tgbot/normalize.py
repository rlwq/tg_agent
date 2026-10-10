"""Разовая нормализация памяти о мире: летописец проходит по всем фактам пачками и приводит их к своим
правилам (атомарные, одно имя на человека, без повторов и без источника). В пачку попадают похожие друг
на друга факты, чтобы дубли и противоречия оказались рядом.

Тратит токены: один вызов летописца на пачку (Haiku, около $0.001 на пачку). Бота на это время лучше
остановить, чтобы он не писал в память одновременно.

Запуск: uv run python -m tgbot.normalize [--batch 20] [--dry-run]
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from anthropic import AsyncAnthropic

from .agents.chronicler import ChronicleResult, run_chronicler
from .agents.common import set_timezone
from .config import Settings, load_env
from .cyclelog import fmt_cost
from .llm import LLM, AnthropicLLM
from .memory.world import WorldMemory, make_embedder
from .models import Fact, StepFailed
from .orchestrator import write_facts
from .storage import Store


def batches(world_memory: WorldMemory, size: int) -> list[list[Fact]]:
    """Пачки похожих фактов: берём первый необработанный и добавляем к нему ближайшие из необработанных."""
    facts = [f for f, _ in world_memory.store.all_facts()]
    left = {f.id: f for f in facts}
    out = []
    while left:
        seed = next(iter(left.values()))
        near = [f for f in world_memory.search(seed.text, len(facts)) if f.id in left and f.id != seed.id]
        batch = [seed, *near[: size - 1]]
        for f in batch:
            left.pop(f.id)
        out.append(batch)
    return out


def planned(result: ChronicleResult) -> list[str]:
    """Изменения словами, без записи в память (--dry-run)."""
    lines = []
    for c in result.changes:
        if c.action == "add":
            lines.append(f"+ «{c.text}»")
        elif c.action == "update" and c.text != c.fact.text:
            lines.append(f"~ «{c.text}» (было «{c.fact.text}»)")
        elif c.action == "update":
            continue
        elif c.action == "delete":
            lines.append(f"− «{c.fact.text}»")
        else:
            lines.append(f"поправка: {c.text}")
    return lines or ["ничего менять не нужно"]


async def normalize(world_memory: WorldMemory, llm: LLM, model: str, size: int, dry_run: bool) -> float:
    """Проходит по всем фактам, печатает изменения. Возвращает стоимость в долларах."""
    cost = 0.0
    groups = batches(world_memory, size)
    for i, batch in enumerate(groups, 1):
        print(f"── пачка {i} из {len(groups)} · {len(batch)} фактов ──")
        for f in batch:
            print(f"  {f.id}: {f.text}")
        try:
            result = await run_chronicler(llm, model, batch, [], set())
        except StepFailed as e:
            print(f"ОШИБКА · {e.reason} · пачка пропущена\n")
            cost += sum(c.cost_usd or 0 for c in e.calls)
            continue
        cost += result.call.cost_usd or 0
        lines = planned(result) if dry_run else await write_facts(world_memory, 0, result)
        print("\n".join(f"  {line}" for line in lines) + "\n")
    return cost


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tgbot.normalize", description=__doc__.split("\n\n")[0])
    parser.add_argument("--batch", type=int, default=20, help="фактов в одном вызове летописца (по умолчанию 20)")
    parser.add_argument("--dry-run", action="store_true", help="только показать изменения, в память не писать")
    args = parser.parse_args()

    load_env()
    settings = Settings.from_env()
    set_timezone(settings.timezone)
    store = Store(settings.data_dir / "bot.sqlite3")
    world_memory = WorldMemory(store, make_embedder(settings), settings)
    if not store.all_facts():
        sys.exit("В памяти о мире нет фактов")
    llm = AnthropicLLM(AsyncAnthropic(), effort=settings.effort_by_step())
    cost = asyncio.run(normalize(world_memory, llm, settings.chronicler_model, max(2, args.batch), args.dry_run))
    print(f"Готово{' (без записи)' if args.dry_run else ''}: фактов теперь {len(store.all_facts())}, "
          f"потрачено {fmt_cost(cost)}")


if __name__ == "__main__":
    main()
