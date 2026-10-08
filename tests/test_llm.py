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


# ---------- tools(): AnthropicLLM с заглушкой клиента ----------

TOOL = {
    "name": "shift_chat",
    "description": "сдвиг",
    "input_schema": {
        "type": "object",
        "properties": {"new_pinned_id": {"type": "string"}},
        "required": ["new_pinned_id"],
        "additionalProperties": False,
    },
}


def tool_resp(*blocks, stop_reason="tool_use", stop_details=None, inp=100, out=20):
    content = [SimpleNamespace(type="thinking", thinking="думаю…", signature="sig")]
    for b in blocks:
        if isinstance(b, str):
            content.append(SimpleNamespace(type="text", text=b))
        else:
            name, data, id = b
            content.append(SimpleNamespace(type="tool_use", id=id, name=name, input=data))
    usage = SimpleNamespace(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=stop_details, usage=usage)


MSGS = [{"role": "user", "content": "PROMPT"}]


async def test_tools_parses_tool_use_and_keeps_thinking():
    client = stub_client(tool_resp("сдвигаю", ("shift_chat", {"new_pinned_id": "5"}, "toolu_1")))
    turn = await AnthropicLLM(client).tools("memory", "claude-opus-5-5", "SYS", MSGS, [TOOL], max_tokens=777)
    assert [(t.id, t.name, t.input) for t in turn.tool_uses] == [("toolu_1", "shift_chat", {"new_pinned_id": "5"})]
    assert turn.text == "сдвигаю"  # thinking в текст не попадает
    assert turn.stop_reason == "tool_use"
    assert [b.type for b in turn.content] == ["thinking", "text", "tool_use"]  # thinking сохранён
    assert turn.content[0].signature == "sig"
    assert turn.call.prompt == "PROMPT" and turn.call.system == "SYS"
    assert '"thinking"' in turn.call.raw and "toolu_1" in turn.call.raw
    assert turn.call.parsed["tool_uses"] == [{"name": "shift_chat", "input": {"new_pinned_id": "5"}}]
    assert turn.call.input_tokens == 100 and turn.call.output_tokens == 20
    kw = client.messages.kwargs[0]
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 777 and kw["system"] == "SYS"
    assert kw["messages"] == MSGS
    assert kw["tools"] == [{**TOOL, "strict": True}]
    assert "tool_choice" not in kw and "thinking" not in kw
    assert "output_config" not in kw  # memory без записи в DEFAULT_EFFORT


async def test_tools_effort_and_prompt_from_tool_results():
    client = stub_client(tool_resp("готово", stop_reason="end_turn"))
    msgs = MSGS + [
        {"role": "assistant", "content": [{"type": "text", "text": "x"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ок"}]},
    ]
    turn = await AnthropicLLM(client, effort={"responder": "high"}).tools("responder", "claude-opus-5-5", "s", msgs, [TOOL])
    assert turn.tool_uses == [] and turn.text == "готово" and turn.stop_reason == "end_turn"
    assert client.messages.kwargs[0]["output_config"] == {"effort": "high"}
    assert client.messages.kwargs[0]["max_tokens"] == 16000
    assert "tool_result" in turn.call.prompt and "ок" in turn.call.prompt


async def test_tools_refusal_no_retry():
    details = SimpleNamespace(category="cyber", explanation="nope")
    client = stub_client(tool_resp(stop_reason="refusal", stop_details=details), tool_resp())
    with pytest.raises(StepFailed) as ei:
        await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])
    assert "отказ модели" in ei.value.reason and "cyber" in ei.value.reason
    assert len(client.messages.kwargs) == 1


async def test_tools_max_tokens_retry_then_ok_and_fail():
    ok = ("shift_chat", {"new_pinned_id": "5"}, "toolu_2")
    client = stub_client(tool_resp("…", stop_reason="max_tokens", inp=10, out=1), tool_resp(ok, inp=10, out=2))
    turn = await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])
    assert turn.call.attempts == 2 and turn.call.input_tokens == 20 and turn.call.output_tokens == 3
    client = stub_client(tool_resp(stop_reason="max_tokens"), tool_resp(stop_reason="max_tokens"), tool_resp(ok))
    with pytest.raises(StepFailed, match="max_tokens"):
        await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])
    assert len(client.messages.kwargs) == 2


async def test_tools_invalid_input_retry():
    bad = ("shift_chat", {"new_pinned_id": 5}, "toolu_3")
    unknown = ("drop_table", {}, "toolu_4")
    good = ("shift_chat", {"new_pinned_id": "5"}, "toolu_5")
    client = stub_client(tool_resp(bad), tool_resp(good))
    turn = await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])
    assert turn.call.attempts == 2 and turn.tool_uses[0].id == "toolu_5"
    client = stub_client(tool_resp(bad), tool_resp(unknown))
    with pytest.raises(StepFailed) as ei:
        await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])
    assert "неизвестный тулл" in ei.value.reason
    assert "не по схеме" in ei.value.calls[0].error
    assert len(client.messages.kwargs) == 2


async def test_tools_api_error():
    import anthropic

    client = stub_client(anthropic.APIConnectionError(request=None))
    with pytest.raises(StepFailed, match="ошибка API"):
        await AnthropicLLM(client).tools("memory", "m", "s", MSGS, [TOOL])


# ---------- tools() на FakeLLM ----------


async def test_fake_tools_turns_and_end():
    llm = FakeLLM({"responder": [[("react", {"message_id": "1"}), ("answer", {"text": "да"})], "готово"]})
    t1 = await llm.tools("responder", "m", "s", MSGS, [])
    assert [(t.id, t.name) for t in t1.tool_uses] == [("tu_1", "react"), ("tu_2", "answer")]
    msgs = MSGS + [
        {"role": "assistant", "content": t1.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ок"}]},
    ]
    t2 = await llm.tools("responder", "m", "s", msgs, [])
    assert t2.tool_uses == [] and t2.text == "готово"
    assert llm.calls[1]["messages"][-1]["content"][0]["tool_use_id"] == "tu_1"
    t3 = await llm.tools("responder", "m", "s", msgs, [])  # ходы кончились → конец без ошибки
    assert t3.tool_uses == [] and t3.text == ""
    with pytest.raises(StepFailed):
        await FakeLLM({"responder": [RuntimeError("boom")]}).tools("responder", "m", "s", MSGS, [])
