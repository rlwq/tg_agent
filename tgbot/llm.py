"""Вызов модели: JSON по схеме или ход с туллами; один повтор при невалидном ответе, StepFailed при провале."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from tgbot.models import LLMCall, StepFailed


@dataclass
class ToolUse:
    id: str
    name: str
    input: dict


@dataclass
class ToolTurn:
    """Один ход модели с туллами."""

    call: LLMCall  # для подробного лога
    tool_uses: list[ToolUse]
    text: str  # текст вне туллов, без thinking
    stop_reason: str
    # содержимое ответа как есть (с thinking-блоками): дописывается в messages как {"role": "assistant", ...}
    content: list


class LLM(Protocol):
    async def json(
        self, step: str, model: str, system: str, prompt: str, schema: dict, max_tokens: int = 4000
    ) -> LLMCall: ...

    async def tools(
        self, step: str, model: str, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 16000
    ) -> ToolTurn: ...


class InvalidOutput(Exception):
    """Ответ модели не JSON или не по схеме (повод для повтора)."""


@dataclass
class Completion:
    """Сырой ответ модели одной попытки."""

    raw: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    refusal: str | None = None  # текст причины отказа, если stop_reason == "refusal"
    # только для tools(): содержимое ответа как есть и вызовы туллов
    content: list = field(default_factory=list)
    tool_uses: list[ToolUse] = field(default_factory=list)


# ---------- проверка JSON по схеме (подмножество JSON Schema, которое мы используем) ----------

_TYPES: dict[str, Any] = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _type_ok(value: Any, t: str) -> bool:
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, _TYPES[t])


def validate(value: Any, schema: dict, path: str = "$") -> None:
    """Бросает InvalidOutput с понятной причиной, если value не подходит под схему."""
    if "anyOf" in schema:
        errors = []
        for sub in schema["anyOf"]:
            try:
                validate(value, sub, path)
                return
            except InvalidOutput as e:
                errors.append(str(e))
        raise InvalidOutput(f"{path}: не подходит ни один вариант ({'; '.join(errors)})")
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(value, x) for x in types):
            raise InvalidOutput(f"{path}: ожидался {'/'.join(types)}, получено {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise InvalidOutput(f"{path}: {value!r} не из {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        raise InvalidOutput(f"{path}: ожидалось {schema['const']!r}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise InvalidOutput(f"{path}: нет поля {key!r}")
        for key, sub in props.items():
            if key in value:
                validate(value[key], sub, f"{path}.{key}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            validate(item, schema["items"], f"{path}[{i}]")


def parse_json(raw: str, schema: dict) -> dict:
    """Разбирает текст ответа в dict и проверяет по схеме."""
    text = raw.strip()
    # на случай ```json ... ``` (структурированный вывод так не делает, но FakeLLM/другие модели могут)
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise InvalidOutput(f"невалидный JSON: {e.msg} (позиция {e.pos})") from None
    validate(data, schema)
    return data


# ---------- общий цикл: попытка, один повтор ----------


class BaseLLM:
    """Общая логика повтора. Наследник реализует _complete → Completion."""

    async def _complete(
        self, step: str, model: str, system: str, prompt: str, schema: dict, max_tokens: int
    ) -> Completion:
        raise NotImplementedError

    async def _complete_tools(
        self, step: str, model: str, system: str, messages: list[dict], tools: list[dict], max_tokens: int
    ) -> Completion:
        raise NotImplementedError

    def _parse(self, raw: str, schema: dict) -> dict:
        return parse_json(raw, schema)

    def _check_tool_uses(self, tool_uses: list[ToolUse], tools: list[dict]) -> None:
        """Каждый вызов: известный тулл и вход по его input_schema."""
        by_name = {t["name"]: t for t in tools}
        for tu in tool_uses:
            tool = by_name.get(tu.name)
            if tool is None:
                raise InvalidOutput(f"неизвестный тулл {tu.name!r}")
            try:
                validate(tu.input, tool["input_schema"], f"{tu.name}")
            except InvalidOutput as e:
                raise InvalidOutput(f"вход тулла не по схеме: {e}") from None

    async def json(
        self, step: str, model: str, system: str, prompt: str, schema: dict, max_tokens: int = 4000
    ) -> LLMCall:
        calls: list[LLMCall] = []
        for attempt in (1, 2):
            call = LLMCall(step=step, model=model, system=system, prompt=prompt, raw="", parsed=None, attempts=attempt)
            calls.append(call)
            t0 = time.monotonic()
            try:
                c = await self._complete(step, model, system, prompt, schema, max_tokens)
            except StepFailed:
                raise
            except Exception as e:  # ошибки API и сети: SDK уже сам повторял
                call.error = f"ошибка API: {type(e).__name__}: {e}"
                raise StepFailed(step, call.error, calls) from None
            finally:
                call.duration_s = time.monotonic() - t0
            call.raw, call.input_tokens, call.output_tokens = c.raw, c.input_tokens, c.output_tokens
            if c.stop_reason == "refusal":
                call.error = f"отказ модели: {c.refusal or 'без подробностей'}"
                raise StepFailed(step, call.error, calls)
            try:
                if c.stop_reason == "max_tokens":
                    raise InvalidOutput(f"ответ обрезан по max_tokens ({max_tokens})")
                call.parsed = self._parse(c.raw, schema)
            except InvalidOutput as e:
                call.error = str(e)
                continue  # ровно один повтор
            # успех: суммируем токены и время всех попыток в одном LLMCall
            if len(calls) > 1:
                call.input_tokens += sum(p.input_tokens for p in calls[:-1])
                call.output_tokens += sum(p.output_tokens for p in calls[:-1])
                call.duration_s += sum(p.duration_s for p in calls[:-1])
            return call
        raise StepFailed(step, calls[-1].error or "невалидный ответ", calls)

    async def tools(
        self, step: str, model: str, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 16000
    ) -> ToolTurn:
        """Один ход модели с туллами (tool_choice auto, схемы strict). Цикл туллов ведёт агент."""
        tools = [{**t, "strict": True} for t in tools]
        prompt = _last_user(messages)
        calls: list[LLMCall] = []
        for attempt in (1, 2):
            call = LLMCall(step=step, model=model, system=system, prompt=prompt, raw="", parsed=None, attempts=attempt)
            calls.append(call)
            t0 = time.monotonic()
            try:
                c = await self._complete_tools(step, model, system, messages, tools, max_tokens)
            except StepFailed:
                raise
            except Exception as e:  # ошибки API и сети: SDK уже сам повторял
                call.error = f"ошибка API: {type(e).__name__}: {e}"
                raise StepFailed(step, call.error, calls) from None
            finally:
                call.duration_s = time.monotonic() - t0
            call.raw, call.input_tokens, call.output_tokens = c.raw, c.input_tokens, c.output_tokens
            if c.stop_reason == "refusal":
                call.error = f"отказ модели: {c.refusal or 'без подробностей'}"
                raise StepFailed(step, call.error, calls)
            try:
                if c.stop_reason == "max_tokens":
                    raise InvalidOutput(f"ответ обрезан по max_tokens ({max_tokens})")
                self._check_tool_uses(c.tool_uses, tools)
            except InvalidOutput as e:
                call.error = str(e)
                continue  # ровно один повтор
            text = "".join(_get(b, "text") or "" for b in c.content if _get(b, "type") == "text")
            call.parsed = {"tool_uses": [{"name": tu.name, "input": tu.input} for tu in c.tool_uses], "text": text}
            if len(calls) > 1:
                call.input_tokens += sum(p.input_tokens for p in calls[:-1])
                call.output_tokens += sum(p.output_tokens for p in calls[:-1])
                call.duration_s += sum(p.duration_s for p in calls[:-1])
            return ToolTurn(call, c.tool_uses, text, c.stop_reason or "", c.content)
        raise StepFailed(step, calls[-1].error or "невалидный ответ", calls)


def _get(block: Any, key: str) -> Any:
    """Поле блока содержимого: объект SDK или dict."""
    return block.get(key) if isinstance(block, dict) else getattr(block, key, None)


def _to_jsonable(x: Any) -> Any:
    """Блоки SDK (pydantic) и dict → обычные dict для лога."""
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json", exclude_none=True)
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if hasattr(x, "__dict__"):
        return {k: _to_jsonable(v) for k, v in vars(x).items()}
    return x


def dump_content(content: Any) -> str:
    return json.dumps(_to_jsonable(content), ensure_ascii=False)


def _last_user(messages: list[dict]) -> str:
    """Последнее сообщение user для лога: текст как есть, блоки (tool_result) — JSON."""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content")
            return content if isinstance(content, str) else dump_content(content)
    return ""


# ---------- реализация на официальном SDK ----------


def supports_effort(model: str) -> bool:
    """Старые модели (Haiku 4.5 и раньше, Claude 3.x) параметр effort не принимают."""
    return not (model.startswith("claude-3") or model.startswith("claude-haiku-4"))


# уровень effort по шагу: дешёвым простым шагам хватает low, остальные идут с дефолтом модели
DEFAULT_EFFORT = {"filter": "low", "summarizer": "low"}


class AnthropicLLM(BaseLLM):
    """Вызов через AsyncAnthropic: json() с output_config.format (json_schema), tools() со strict-туллами.

    `effort` задаёт уровень по имени шага (по умолчанию DEFAULT_EFFORT); шаг без записи
    идёт с дефолтом модели. Для моделей без поддержки effort он не передаётся.
    Thinking не трогаем: у новых моделей он адаптивный по умолчанию, отключать
    его у Opus 5.5 нельзя. Prefill не используем.
    """

    def __init__(self, client: Any, effort: dict[str, str] | None = None):
        self.client = client  # anthropic.AsyncAnthropic
        self.effort = DEFAULT_EFFORT if effort is None else effort

    async def _complete(
        self, step: str, model: str, system: str, prompt: str, schema: dict, max_tokens: int
    ) -> Completion:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        effort = self.effort.get(step)
        if effort and supports_effort(model):
            output_config["effort"] = effort
        resp = await self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        in_tok, out_tok = _usage(resp)
        # текст ответа: только text-блоки, thinking пропускаем
        raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return Completion(raw, in_tok, out_tok, resp.stop_reason, _refusal(resp))

    async def _complete_tools(
        self, step: str, model: str, system: str, messages: list[dict], tools: list[dict], max_tokens: int
    ) -> Completion:
        kwargs: dict[str, Any] = {}
        effort = self.effort.get(step)
        if effort and supports_effort(model):
            kwargs["output_config"] = {"effort": effort}
        # tool_choice не задаём: на Opus 5.5 принудительный выбор даёт 400, по умолчанию auto
        resp = await self.client.messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=messages, tools=tools, **kwargs
        )
        in_tok, out_tok = _usage(resp)
        content = list(resp.content)  # как есть, с thinking-блоками и подписями
        tool_uses = [
            ToolUse(id=b.id, name=b.name, input=b.input if isinstance(b.input, dict) else {})
            for b in content
            if getattr(b, "type", None) == "tool_use"
        ]
        return Completion(
            dump_content(content), in_tok, out_tok, resp.stop_reason, _refusal(resp), content=content, tool_uses=tool_uses
        )


def _usage(resp: Any) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    in_tok = (getattr(usage, "input_tokens", 0) or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0) + (
        getattr(usage, "cache_creation_input_tokens", 0) or 0
    )
    return in_tok, getattr(usage, "output_tokens", 0) or 0


def _refusal(resp: Any) -> str | None:
    if resp.stop_reason != "refusal":
        return None
    details = getattr(resp, "stop_details", None)
    parts = [getattr(details, "category", None), getattr(details, "explanation", None)] if details else []
    return ", ".join(str(x) for x in parts if x) or None
