"""Подделки для тестов без сети.

FakeLLM({"filter": [{...}], "responder": [...]}): на каждый вызов шага берёт следующий ответ из списка.
Ответ может быть dict (валидный JSON), строкой (сырой текст, например битый JSON) или исключением
(экземпляр или класс): исключение пробрасывается как ошибка API → StepFailed.
Повтор при битом JSON и StepFailed работают как в настоящем LLM (общий BaseLLM).
По умолчанию схема не проверяется (только разбор JSON), чтобы в тестах можно было давать неполные dict;
strict=True включает полную проверку по схеме.
Все вызовы пишутся в .calls: dict с step, model, system, prompt (части склеены через пустую строку),
parts (части как есть), schema, max_tokens.
"""

from __future__ import annotations

import json
from typing import Any

from tgbot.llm import BaseLLM, Completion, InvalidOutput, parse_json


class FakeLLM(BaseLLM):
    def __init__(self, responses: dict[str, list[Any]] | None = None, strict: bool = False):
        self.responses = {k: list(v) for k, v in (responses or {}).items()}
        self.strict = strict
        self.calls: list[dict[str, Any]] = []

    def add(self, step: str, *answers: Any) -> None:
        """Дописать ответы для шага."""
        self.responses.setdefault(step, []).extend(answers)

    def steps(self) -> list[str]:
        """Имена шагов в порядке вызовов (повторы видны дважды)."""
        return [c["step"] for c in self.calls]

    async def _complete(self, step, model, system, parts, schema, max_tokens, images=None) -> Completion:
        prompt = "\n\n".join(parts)
        self.calls.append({
            "step": step, "model": model, "system": system, "prompt": prompt, "parts": list(parts),
            "schema": schema, "max_tokens": max_tokens, "images": list(images or []),
        })
        queue = self.responses.get(step)
        if not queue:
            raise AssertionError(f"FakeLLM: нет заготовленного ответа для шага {step!r}")
        answer = queue.pop(0)
        if isinstance(answer, BaseException) or (isinstance(answer, type) and issubclass(answer, BaseException)):
            raise answer
        raw = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
        return Completion(raw=raw, input_tokens=len(system + prompt) // 4, output_tokens=len(raw) // 4, stop_reason="end_turn")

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
