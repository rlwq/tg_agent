"""Тесты вызова модели: повтор, StepFailed, стоимость, кеш, разбор ответа SDK (без сети)."""

import json
import math
import base64
from types import SimpleNamespace

import pytest

from tests.fakes import FakeLLM
from tgbot.llm import CACHE_READ, MAX_OUTPUT, PRICES, AnthropicLLM, InvalidOutput, cost_usd, parse_json, validate
from tgbot.models import LLMCall, StepFailed

SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["pass", "skip"]},
        "flag": {"type": "boolean"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "items": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decision", "flag", "note", "items"],
    "additionalProperties": False,
}
GOOD = {"decision": "pass", "flag": True, "note": None, "items": ["a"]}


# ---------- проверка схемы ----------


def test_validate_ok_and_errors():
    validate(GOOD, SCHEMA)
    with pytest.raises(InvalidOutput, match="decision"):
        validate({**GOOD, "decision": "maybe"}, SCHEMA)
    with pytest.raises(InvalidOutput, match="flag"):
        validate({**GOOD, "flag": "yes"}, SCHEMA)
    with pytest.raises(InvalidOutput, match="нет поля"):
        validate({"decision": "pass"}, SCHEMA)
    with pytest.raises(InvalidOutput):
        validate({**GOOD, "items": [1]}, SCHEMA)
    with pytest.raises(InvalidOutput):
        parse_json("[1, 2]", SCHEMA)
    with pytest.raises(InvalidOutput, match="невалидный JSON"):
        parse_json('{"decision": ', SCHEMA)


# ---------- повтор на FakeLLM ----------


async def test_retry_once_then_ok():
    llm = FakeLLM({"filter": ['{"decision": "pa', GOOD]})
    call = await llm.json("filter", "m", "sys", "prompt", SCHEMA)
    assert call.parsed == GOOD
    assert call.attempts == 2
    assert llm.steps() == ["filter", "filter"]
    assert call.tokens > 0


async def test_two_bad_answers_raise_step_failed():
    llm = FakeLLM({"filter": ["not json", "{also bad"]})
    with pytest.raises(StepFailed) as ei:
        await llm.json("filter", "m", "sys", "prompt", SCHEMA)
    e = ei.value
    assert e.step == "filter"
    assert "невалидный JSON" in e.reason
    assert len(e.calls) == 2 and all(c.parsed is None for c in e.calls)
    assert e.calls[0].raw == "not json"


async def test_strict_fake_checks_schema():
    llm = FakeLLM({"filter": [{"decision": "x"}, {"decision": "x"}]}, strict=True)
    with pytest.raises(StepFailed):
        await llm.json("filter", "m", "s", "p", SCHEMA)


async def test_exception_is_step_failed_without_retry():
    llm = FakeLLM({"filter": [RuntimeError("boom"), GOOD]})
    with pytest.raises(StepFailed, match="boom"):
        await llm.json("filter", "m", "s", "p", SCHEMA)
    assert len(llm.calls) == 1




async def test_prompt_parts_joined_for_log():
    llm = FakeLLM({"filter": [GOOD]})
    call = await llm.json("filter", "m", "sys", ["часть 1", "часть 2"], SCHEMA)
    assert call.prompt == "часть 1\n\nчасть 2"
    assert llm.calls[0]["parts"] == ["часть 1", "часть 2"]


def test_parse_json_strips_code_fence():
    assert parse_json('```json\n{"decision": "pass", "flag": true, "note": null, "items": []}\n```', SCHEMA)["flag"] is True


# ---------- стоимость ----------


def test_cost_usd():
    # haiku: $0.10 / $0.50 за миллион, чтение кеша 0.1 входа, запись 1.25 входа
    assert math.isclose(cost_usd("claude-haiku-5-5", 1000, 100, 2000, 400), (100 + 50 + 20 + 50) / 1e6)
    # у opus своя доля чтения кеша
    assert CACHE_READ["claude-opus-5-5"] == 0.05
    assert math.isclose(cost_usd("claude-opus-5-5", 1000, 100, 10000), (4000 + 2000 + 2000) / 1e6)
    assert cost_usd("claude-opus-5-5", 0, 0) == 0
    assert cost_usd("неизвестная-модель", 1000, 100) is None
    assert set(PRICES) >= {"claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"}


def test_llmcall_tokens_sum_all_four():
    c = LLMCall(step="s", model="m", system="", prompt="", raw="", parsed=None,
                input_tokens=10, output_tokens=5, cache_read_tokens=100, cache_write_tokens=20)
    assert c.tokens == 135
    assert LLMCall(step="s", model="m", system="", prompt="", raw="", parsed=None).cost_usd is None


async def test_fake_retry_sums_tokens_and_cost():
    llm = FakeLLM({"filter": ["{bad json, very bad", GOOD]})
    call = await llm.json("filter", "claude-haiku-5-5", "система", "промпт", SCHEMA)
    first = len("система" + "промпт") // 4
    assert call.input_tokens == 2 * first
    assert call.output_tokens == len("{bad json, very bad") // 4 + len(json.dumps(GOOD)) // 4
    assert math.isclose(call.cost_usd, cost_usd("claude-haiku-5-5", call.input_tokens, call.output_tokens))


async def test_unknown_model_cost_is_none():
    call = await FakeLLM({"filter": [GOOD]}).json("filter", "m", "s", "p", SCHEMA)
    assert call.cost_usd is None


# ---------- AnthropicLLM с заглушкой клиента ----------

CACHE = {"type": "ephemeral"}


class StubMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.kwargs = []

    async def create(self, **kwargs):
        self.kwargs.append(kwargs)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def stream(self, **kwargs):
        messages = self

        class Stream:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get_final_message(self):
                kwargs["streamed"] = True
                return await messages.create(**kwargs)

        return Stream()


def stub_client(*responses):
    return SimpleNamespace(messages=StubMessages(responses))


def resp(text, stop_reason="end_turn", thinking=True, stop_details=None, inp=100, out=20, read=5, write=None):
    content = []
    if thinking:
        content.append(SimpleNamespace(type="thinking", thinking="думаю…", signature="x"))
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    usage = SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=read,
                            cache_creation_input_tokens=write)
    return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=stop_details, usage=usage)


OK = json.dumps(GOOD)


async def test_big_max_tokens_go_through_stream():
    # без стрима SDK отказывает в запросах с большим max_tokens; летописец идёт без лимита (MAX_OUTPUT)
    client = stub_client(resp(OK), resp(OK))
    llm = AnthropicLLM(client)
    call = await llm.json("chronicler", "claude-haiku-5-5", "SYS", "P", SCHEMA, max_tokens=MAX_OUTPUT)
    assert call.parsed == GOOD
    await llm.json("filter", "claude-haiku-5-5", "SYS", "P", SCHEMA, max_tokens=4000)
    assert client.messages.kwargs[0]["streamed"] and client.messages.kwargs[0]["max_tokens"] == MAX_OUTPUT
    assert "streamed" not in client.messages.kwargs[1]


async def test_anthropic_request_shape_and_cache():
    client = stub_client(resp(OK))
    llm = AnthropicLLM(client)
    call = await llm.json("filter", "claude-haiku-5-5", "SYS", ["ПАМЯТЬ", "ФАКТЫ", "НОВОЕ"], SCHEMA, max_tokens=1234)
    assert call.parsed == GOOD and call.raw == OK  # thinking в ответ не попадает
    assert call.prompt == "ПАМЯТЬ\n\nФАКТЫ\n\nНОВОЕ" and call.system == "SYS"
    kw = client.messages.kwargs[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["max_tokens"] == 1234
    assert kw["system"] == [{"type": "text", "text": "SYS", "cache_control": CACHE}]
    assert kw["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "ПАМЯТЬ", "cache_control": CACHE},
        {"type": "text", "text": "ФАКТЫ", "cache_control": CACHE},
        {"type": "text", "text": "НОВОЕ"},  # последняя часть меняется каждый раз, без кеша
    ]}]
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert kw["output_config"]["effort"] == "low"  # DEFAULT_EFFORT для filter
    assert "thinking" not in kw  # thinking не трогаем


async def test_anthropic_string_prompt_not_cached():
    client = stub_client(resp(OK))
    await AnthropicLLM(client).json("memory", "claude-haiku-5-5", "SYS", "PROMPT", SCHEMA)
    kw = client.messages.kwargs[0]
    assert kw["messages"] == [{"role": "user", "content": [{"type": "text", "text": "PROMPT"}]}]
    assert kw["system"][0]["cache_control"] == CACHE  # system кешируется всегда


async def test_anthropic_image_goes_before_text():
    client = stub_client(resp(OK))
    jpeg, png = b"\xff\xd8\xff\xe0jpeg", b"\x89PNG\r\n\x1a\npng"
    await AnthropicLLM(client).json("vision", "claude-haiku-5-5", "SYS", "PROMPT", SCHEMA, images=[jpeg, png])
    content = client.messages.kwargs[0]["messages"][0]["content"]
    assert [b["type"] for b in content] == ["image", "image", "text"]
    assert content[0]["source"] == {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}
    assert content[1]["source"]["media_type"] == "image/png"
    assert "effort" not in client.messages.kwargs[0]["output_config"]  # зрение идёт с дефолтом модели


async def test_anthropic_at_most_three_cached_parts():
    client = stub_client(resp(OK))
    await AnthropicLLM(client).json("memory", "m", "s", ["1", "2", "3", "4", "5"], SCHEMA)
    content = client.messages.kwargs[0]["messages"][0]["content"]
    assert ["cache_control" in b for b in content] == [True, True, True, False, False]


async def test_anthropic_usage_tokens_and_cost():
    client = stub_client(resp(OK, inp=100, out=20, read=5, write=None))
    call = await AnthropicLLM(client).json("filter", "claude-haiku-5-5", "s", "p", SCHEMA)
    assert (call.input_tokens, call.output_tokens, call.cache_read_tokens, call.cache_write_tokens) == (100, 20, 5, 0)
    assert call.tokens == 125
    assert math.isclose(call.cost_usd, cost_usd("claude-haiku-5-5", 100, 20, 5, 0))
    client = stub_client(resp(OK, inp=10, out=3, read=0, write=2000))
    call = await AnthropicLLM(client).json("responder", "claude-opus-5-5", "s", "p", SCHEMA)
    assert call.cache_write_tokens == 2000
    assert math.isclose(call.cost_usd, (10 * 4 + 3 * 20 + 2000 * 4 * 1.25) / 1e6)
    # без usage — нули, а не ошибка
    no_usage = SimpleNamespace(content=[SimpleNamespace(type="text", text=OK)], stop_reason="end_turn")
    call = await AnthropicLLM(stub_client(no_usage)).json("filter", "m", "s", "p", SCHEMA)
    assert call.tokens == 0 and call.cost_usd is None


async def test_anthropic_effort_rules():
    client = stub_client(*[resp(OK) for _ in range(5)])
    llm = AnthropicLLM(client)
    await llm.json("responder", "claude-opus-5-5", "s", "p", SCHEMA)
    assert "effort" not in client.messages.kwargs[0]["output_config"]  # дефолт модели
    await llm.json("associations", "claude-haiku-5-5", "s", "p", SCHEMA)
    assert client.messages.kwargs[1]["output_config"]["effort"] == "low"
    await llm.json("filter", "claude-haiku-4-5", "s", "p", SCHEMA)
    assert "effort" not in client.messages.kwargs[2]["output_config"]  # старая модель без effort
    # свой словарь effort заменяет дефолтный целиком
    custom = AnthropicLLM(client, effort={"responder": "high"})
    await custom.json("responder", "claude-opus-5-5", "s", "p", SCHEMA)
    assert client.messages.kwargs[3]["output_config"]["effort"] == "high"
    await custom.json("filter", "claude-haiku-5-5", "s", "p", SCHEMA)
    assert "effort" not in client.messages.kwargs[4]["output_config"]


async def test_anthropic_retry_sums_tokens_and_cost():
    client = stub_client(resp("{bad", inp=10, out=1, read=100, write=50), resp(OK, inp=10, out=2, read=150, write=None))
    call = await AnthropicLLM(client).json("memory", "claude-haiku-5-5", "s", "p", SCHEMA)
    assert call.attempts == 2 and call.parsed == GOOD
    assert call.input_tokens == 20 and call.output_tokens == 3
    assert call.cache_read_tokens == 250 and call.cache_write_tokens == 50
    assert math.isclose(call.cost_usd, cost_usd("claude-haiku-5-5", 10, 1, 100, 50) + cost_usd("claude-haiku-5-5", 10, 2, 150))
    assert len(client.messages.kwargs) == 2


async def test_anthropic_invalid_json_twice_fails():
    client = stub_client(resp("{bad"), resp("[]"), resp(OK))
    with pytest.raises(StepFailed) as ei:
        await AnthropicLLM(client).json("memory", "m", "s", "p", SCHEMA)
    assert len(client.messages.kwargs) == 2  # ровно один повтор
    assert [c.attempts for c in ei.value.calls] == [1, 2]
    assert "невалидный JSON" in ei.value.calls[0].error


async def test_anthropic_refusal_no_retry():
    details = SimpleNamespace(category="cyber", explanation="nope")
    client = stub_client(resp("", stop_reason="refusal", stop_details=details), resp(OK))
    with pytest.raises(StepFailed) as ei:
        await AnthropicLLM(client).json("responder", "claude-haiku-5-5", "s", "p", SCHEMA)
    assert "отказ модели" in ei.value.reason and "cyber, nope" in ei.value.reason
    assert len(client.messages.kwargs) == 1
    c = ei.value.calls[0]
    assert c.input_tokens == 100 and c.cache_read_tokens == 5 and c.cost_usd is not None  # токены отказа видны в логе
    client = stub_client(resp("", stop_reason="refusal"))
    with pytest.raises(StepFailed, match="без подробностей"):
        await AnthropicLLM(client).json("responder", "m", "s", "p", SCHEMA)


async def test_anthropic_max_tokens_retries():
    client = stub_client(resp('{"decision"', stop_reason="max_tokens"), resp('{"de', stop_reason="max_tokens"))
    with pytest.raises(StepFailed, match="max_tokens"):
        await AnthropicLLM(client).json("memory", "m", "s", "p", SCHEMA, max_tokens=50)
    assert len(client.messages.kwargs) == 2
    # обрезанный ответ, даже если он случайно валидный JSON, повторяется
    client = stub_client(resp(OK, stop_reason="max_tokens"), resp(OK))
    call = await AnthropicLLM(client).json("memory", "m", "s", "p", SCHEMA)
    assert call.attempts == 2 and call.parsed == GOOD


async def test_anthropic_api_error():
    import anthropic

    client = stub_client(anthropic.APIConnectionError(request=None))
    with pytest.raises(StepFailed, match="ошибка API") as ei:
        await AnthropicLLM(client).json("filter", "m", "s", "p", SCHEMA)
    assert len(ei.value.calls) == 1
