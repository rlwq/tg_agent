"""Вызов модели: JSON по схеме, один повтор при невалидном ответе, StepFailed при провале.

Кеш: system и все части prompt, кроме последней, помечаются cache_control. Так неизменное начало запроса
(инструкции, память о чате) между циклами читается из кеша по ~0.1 цены. Начало короче минимума модели
(512 токенов у текущих моделей) API молча не кеширует, лишних затрат это не даёт.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol
from collections.abc import Callable

from tgbot.models import LLMCall, StepFailed

# части пользовательского промпта: все, кроме последней, кешируются
Prompt = str | list[str]


class LLM(Protocol):
    async def json(
        self, step: str, model: str, system: str, prompt: Prompt, schema: dict, max_tokens: int = 4000,
        images: list[bytes] | None = None,
    ) -> LLMCall: ...


class InvalidOutput(Exception):
    """Ответ модели не JSON или не по схеме (повод для повтора)."""


@dataclass
class Completion:
    """Сырой ответ модели одной попытки. input_tokens — вход без кеша."""

    raw: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str | None = None
    refusal: str | None = None  # текст причины отказа, если stop_reason == "refusal"


# ---------- цены ----------

# $ за миллион токенов: вход и выход. Запись в кеш (5 мин) = 1.25 входа, чтение = CACHE_READ входа
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-1": (10.00, 50.00),
}
CACHE_READ: dict[str, float] = {"claude-opus-5-5": 0.05, "claude-fable-5-1": 0.025}


def cost_usd(model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float | None:
    """Стоимость вызова в долларах по PRICES; None, если цены модели нет в таблице."""
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    read = CACHE_READ.get(model, 0.1)
    return (inp * pin + out * pout + cache_read * pin * read + cache_write * pin * 1.25) / 1_000_000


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
        self, step: str, model: str, system: str, parts: list[str], schema: dict, max_tokens: int,
        images: list[bytes] | None = None,
    ) -> Completion:
        raise NotImplementedError

    def _parse(self, raw: str, schema: dict) -> dict:
        return parse_json(raw, schema)

    async def json(
        self, step: str, model: str, system: str, prompt: Prompt, schema: dict, max_tokens: int = 4000,
        images: list[bytes] | None = None,
    ) -> LLMCall:
        """images — картинки (байты файла), модель видит их перед текстом промпта."""
        parts = [prompt] if isinstance(prompt, str) else list(prompt)
        text = "\n\n".join(parts)  # для лога: промпт целиком
        calls: list[LLMCall] = []
        for attempt in (1, 2):
            call = LLMCall(step=step, model=model, system=system, prompt=text, raw="", parsed=None, attempts=attempt)
            calls.append(call)
            t0 = time.monotonic()
            try:
                c = await self._complete(step, model, system, parts, schema, max_tokens, images)
            except StepFailed:
                raise
            except Exception as e:  # ошибки API и сети: SDK уже сам повторял
                call.error = f"ошибка API: {type(e).__name__}: {e}"
                raise StepFailed(step, call.error, calls) from None
            finally:
                call.duration_s = time.monotonic() - t0
            call.raw = c.raw
            call.input_tokens, call.output_tokens = c.input_tokens, c.output_tokens
            call.cache_read_tokens, call.cache_write_tokens = c.cache_read_tokens, c.cache_write_tokens
            call.cost_usd = cost_usd(model, c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens)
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
            # успех: суммируем токены, стоимость и время всех попыток в одном LLMCall
            for p in calls[:-1]:
                call.input_tokens += p.input_tokens
                call.output_tokens += p.output_tokens
                call.cache_read_tokens += p.cache_read_tokens
                call.cache_write_tokens += p.cache_write_tokens
                call.duration_s += p.duration_s
                if call.cost_usd is not None and p.cost_usd is not None:
                    call.cost_usd += p.cost_usd
            return call
        raise StepFailed(step, calls[-1].error or "невалидный ответ", calls)


# ---------- реализация на официальном SDK ----------


def supports_effort(model: str) -> bool:
    """Старые модели (Haiku 4.5 и раньше, Claude 3.x) параметр effort не принимают."""
    return not (model.startswith("claude-3") or model.startswith("claude-haiku-4"))


# уровень effort по шагу, если не передан явно (в проде его задают настройки, см. Settings.effort_by_step)
DEFAULT_EFFORT = {"filter": "low", "associations": "low"}

CACHE = {"type": "ephemeral"}  # 5 минут; каждое чтение продлевает
# Потолок ответа модели: «без лимита» для шагов, где модель может долго думать (thinking входит в max_tokens).
# Платится только то, что реально потрачено. С таким max_tokens SDK требует стриминг, см. STREAM_FROM
MAX_OUTPUT = 64000
STREAM_FROM = 16000  # с этого max_tokens запрос идёт стримом: без него SDK отказывает в долгих запросах
MAX_CACHED_PARTS = 3  # всего точек кеша не больше 4: system и до трёх частей prompt


def image_type(data: bytes) -> str:
    """Тип картинки по первым байтам файла (Telegram отдаёт фото в JPEG)."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return "image/jpeg"


class AnthropicLLM(BaseLLM):
    """Вызов через AsyncAnthropic с output_config.format (json_schema).

    `effort` задаёт уровень по имени шага (по умолчанию DEFAULT_EFFORT); шаг без записи
    идёт с дефолтом модели. Можно передать функцию, возвращающую такой словарь: тогда уровень читается
    на каждом вызове (так настройки из панели применяются без перезапуска). Для моделей без поддержки effort он не передаётся.
    Thinking не трогаем: у новых моделей он адаптивный по умолчанию, отключать
    его у Opus 5.5 нельзя. Prefill не используем.
    """

    def __init__(self, client: Any, effort: dict[str, str] | Callable[[], dict[str, str]] | None = None):
        self.client = client  # anthropic.AsyncAnthropic
        self.effort = DEFAULT_EFFORT if effort is None else effort

    async def _complete(
        self, step: str, model: str, system: str, parts: list[str], schema: dict, max_tokens: int,
        images: list[bytes] | None = None,
    ) -> Completion:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        effort = (self.effort() if callable(self.effort) else self.effort).get(step)
        if effort and supports_effort(model):
            output_config["effort"] = effort
        cached = set(range(len(parts) - 1)[:MAX_CACHED_PARTS])
        content: list[dict[str, Any]] = [
            {"type": "image", "source": {"type": "base64", "media_type": image_type(img),
                                         "data": base64.b64encode(img).decode()}}
            for img in images or []
        ]
        content += [
            {"type": "text", "text": p, **({"cache_control": CACHE} if i in cached else {})}
            for i, p in enumerate(parts)
        ]
        kwargs = dict(
            model=model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": CACHE}],
            messages=[{"role": "user", "content": content}],
            output_config=output_config,
        )
        if max_tokens >= STREAM_FROM:
            async with self.client.messages.stream(**kwargs) as stream:
                resp = await stream.get_final_message()
        else:
            resp = await self.client.messages.create(**kwargs)
        usage = getattr(resp, "usage", None)
        # текст ответа: только text-блоки, thinking пропускаем
        raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return Completion(
            raw=raw,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            stop_reason=resp.stop_reason,
            refusal=_refusal(resp),
        )


def _refusal(resp: Any) -> str | None:
    if resp.stop_reason != "refusal":
        return None
    details = getattr(resp, "stop_details", None)
    parts = [getattr(details, "category", None), getattr(details, "explanation", None)] if details else []
    return ", ".join(str(x) for x in parts if x) or None
