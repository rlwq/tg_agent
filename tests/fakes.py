"""Подделки для тестов без сети.

FakeLLM({"filter": [{...}], "responder": [...]}): на каждый вызов шага берёт следующий ответ из списка.
Ответ может быть dict (валидный JSON), строкой (сырой текст, например битый JSON) или исключением
(экземпляр или класс): исключение пробрасывается как ошибка API → StepFailed.
Повтор при битом JSON и StepFailed работают как в настоящем LLM (общий BaseLLM).
По умолчанию схема не проверяется (только разбор JSON), чтобы в тестах можно было давать неполные dict;
strict=True включает полную проверку по схеме.
Все вызовы пишутся в .calls (dict с step, model, system, prompt, schema, max_tokens).

tools(): ответы шага — «ходы». Ход = список пар (name, input) — вызовы туллов (id tu_1, tu_2, …),
строка — только текст без туллов, пустой список — ход без туллов, исключение — ошибка API.
Ходы кончились → ход без туллов (конец цепочки), не ошибка. Вход туллов проверяется по схеме только при strict=True.
В .calls для tools() пишется dict с step, model, system, messages (копия списка), tools, max_tokens.
"""

from __future__ import annotations

import json
from typing import Any

from tgbot.llm import BaseLLM, Completion, InvalidOutput, ToolUse, dump_content, parse_json


class FakeLLM(BaseLLM):
    def __init__(self, responses: dict[str, list[Any]] | None = None, strict: bool = False):
        self.responses = {k: list(v) for k, v in (responses or {}).items()}
        self.strict = strict
        self.calls: list[dict[str, Any]] = []
        self._tool_ids = 0

    def add(self, step: str, *answers: Any) -> None:
        """Дописать ответы для шага."""
        self.responses.setdefault(step, []).extend(answers)

    def steps(self) -> list[str]:
        """Имена шагов в порядке вызовов (повторы видны дважды)."""
        return [c["step"] for c in self.calls]

    async def _complete(self, step, model, system, prompt, schema, max_tokens) -> Completion:
        self.calls.append(
            {"step": step, "model": model, "system": system, "prompt": prompt, "schema": schema, "max_tokens": max_tokens}
        )
        queue = self.responses.get(step)
        if not queue:
            raise AssertionError(f"FakeLLM: нет заготовленного ответа для шага {step!r}")
        answer = queue.pop(0)
        if isinstance(answer, BaseException) or (isinstance(answer, type) and issubclass(answer, BaseException)):
            raise answer
        raw = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        return Completion(raw=raw, input_tokens=len(system + prompt) // 4, output_tokens=len(raw) // 4, stop_reason="end_turn")

    async def _complete_tools(self, step, model, system, messages, tools, max_tokens) -> Completion:
        self.calls.append(
            {"step": step, "model": model, "system": system, "messages": list(messages), "tools": tools, "max_tokens": max_tokens}
        )
        queue = self.responses.get(step)
        turn: Any = queue.pop(0) if queue else []
        if isinstance(turn, BaseException) or (isinstance(turn, type) and issubclass(turn, BaseException)):
            raise turn
        content: list[dict] = []
        uses: list[ToolUse] = []
        if isinstance(turn, str):
            content.append({"type": "text", "text": turn})
        else:
            for name, inp in turn:
                self._tool_ids += 1
                tu = ToolUse(id=f"tu_{self._tool_ids}", name=name, input=inp)
                uses.append(tu)
                content.append({"type": "tool_use", "id": tu.id, "name": name, "input": inp})
        raw = dump_content(content)
        return Completion(
            raw=raw,
            input_tokens=len(system + dump_content(messages)) // 4,
            output_tokens=len(raw) // 4,
            stop_reason="tool_use" if uses else "end_turn",
            content=content,
            tool_uses=uses,
        )

    def _check_tool_uses(self, tool_uses, tools) -> None:
        if self.strict:
            super()._check_tool_uses(tool_uses, tools)

    def _parse(self, raw: str, schema: dict) -> dict:
        if self.strict:
            return parse_json(raw, schema)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise InvalidOutput(f"невалидный JSON: {e.msg}") from None
        if not isinstance(data, dict):
            raise InvalidOutput("ожидался объект")
        return data
