"""Тесты вызова модели: повтор, StepFailed, разбор ответа SDK (без сети)."""

from types import SimpleNamespace

import pytest

from tests.fakes import FakeLLM
from tgbot.llm import AnthropicLLM, InvalidOutput, parse_json, validate
from tgbot.models import StepFailed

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


# ---------- AnthropicLLM с заглушкой клиента ----------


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


def stub_client(*responses):
    return SimpleNamespace(messages=StubMessages(responses))


def resp(text, stop_reason="end_turn", thinking=True, stop_details=None, inp=100, out=20):
    content = []
    if thinking:
        content.append(SimpleNamespace(type="thinking", thinking="думаю…", signature="x"))
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    usage = SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=5, cache_creation_input_tokens=None)
    return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=stop_details, usage=usage)


async def test_anthropic_parses_text_and_tokens():
    import json

    client = stub_client(resp(json.dumps(GOOD)))
    llm = AnthropicLLM(client)
    call = await llm.json("filter", "claude-haiku-5-5", "SYS", "PROMPT", SCHEMA, max_tokens=1234)
    assert call.parsed == GOOD
    assert call.input_tokens == 105 and call.output_tokens == 20
    assert call.raw == json.dumps(GOOD)
    kw = client.messages.kwargs[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert kw["max_tokens"] == 1234
    assert kw["system"] == "SYS"
    assert kw["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert kw["output_config"]["effort"] == "low"  # DEFAULT_EFFORT для filter
    assert "thinking" not in kw  # thinking не трогаем


async def test_anthropic_effort_rules():
    import json

    client = stub_client(resp(json.dumps(GOOD)), resp(json.dumps(GOOD)))
    llm = AnthropicLLM(client)
    await llm.json("responder", "claude-opus-5-5", "s", "p", SCHEMA)
    assert "effort" not in client.messages.kwargs[0]["output_config"]  # дефолт модели
    await llm.json("filter", "claude-haiku-4-5", "s", "p", SCHEMA)
    assert "effort" not in client.messages.kwargs[1]["output_config"]  # старая модель без effort


async def test_anthropic_retry_sums_tokens():
    import json

    client = stub_client(resp("{bad", inp=10, out=1), resp(json.dumps(GOOD), inp=10, out=2))
    call = await AnthropicLLM(client).json("memory", "m", "s", "p", SCHEMA)
    assert call.attempts == 2
    assert call.input_tokens == 30 and call.output_tokens == 3


async def test_anthropic_refusal_no_retry():
    details = SimpleNamespace(category="cyber", explanation="nope")
    client = stub_client(resp("", stop_reason="refusal", stop_details=details), resp("{}"))
    with pytest.raises(StepFailed) as ei:
        await AnthropicLLM(client).json("responder", "m", "s", "p", SCHEMA)
    assert "отказ модели" in ei.value.reason and "cyber" in ei.value.reason
    assert len(client.messages.kwargs) == 1
    assert ei.value.calls[0].input_tokens == 105


async def test_anthropic_max_tokens_retries_then_fails():
    client = stub_client(resp('{"decision"', stop_reason="max_tokens"), resp('{"de', stop_reason="max_tokens"))
    with pytest.raises(StepFailed, match="max_tokens"):
        await AnthropicLLM(client).json("memory", "m", "s", "p", SCHEMA)
    assert len(client.messages.kwargs) == 2


async def test_anthropic_api_error():
    import anthropic

    client = stub_client(anthropic.APIConnectionError(request=None))
    with pytest.raises(StepFailed, match="ошибка API"):
        await AnthropicLLM(client).json("filter", "m", "s", "p", SCHEMA)
