"""工具调用（function calling）测试。"""
import json

from gateway.prompt import ToolStreamParser, parse_tool_call

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Get time",
        "parameters": {"type": "object", "properties": {}}}},
]


def test_tools_injected_into_prompt(make_client, backend):
    backend.set_text("ok")
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS,
                                         "messages": [{"role": "user", "content": "weather?"}]})
    prompt = backend.requests[-1].content
    assert "get_weather" in prompt and "Get weather" in prompt
    assert "</tool_call>" in prompt


def test_tool_call_parsed_non_stream(make_client, backend):
    backend.set_text('<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>')
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS,
                                             "messages": [{"role": "user", "content": "weather?"}]})
    d = r.json()["choices"][0]
    assert d["finish_reason"] == "tool_calls"
    tc = d["message"]["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "get_weather"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Paris"}


def test_tool_call_stream_chunk_split(make_client, backend):
    # 标签被拆到多个 chunk
    raw = '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    backend.script = [("text", raw[i:i + 5]) for i in range(0, len(raw), 5)] + [("finish", "stop")]
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS, "stream": True,
                                             "messages": [{"role": "user", "content": "weather?"}]})
    evs = [json.loads(l[6:]) for l in r.text.splitlines()
           if l.startswith("data: ") and l[6:] != "[DONE]"]
    calls = [e["choices"][0]["delta"]["tool_calls"][0]
             for e in evs if e["choices"] and e["choices"][0]["delta"].get("tool_calls")]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
    finish = [e["choices"][0]["finish_reason"] for e in evs if e["choices"]][-1]
    assert finish == "tool_calls"


def test_tool_call_unknown_tool_kept_as_text(make_client, backend):
    backend.set_text('<tool_call>{"name": "unknown_tool", "arguments": {}}</tool_call>')
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS,
                                             "messages": [{"role": "user", "content": "x"}]})
    d = r.json()["choices"][0]
    assert d["finish_reason"] == "stop"
    assert "unknown_tool" in d["message"]["content"]


def test_tool_result_role_flattened(make_client, backend):
    backend.set_text("done")
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS, "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "Sunny 20C"},
    ]})
    prompt = backend.requests[-1].content
    assert "Sunny 20C" in prompt and "Tool result" in prompt and "get_weather" in prompt


def test_required_tool_choice_in_prompt(make_client, backend):
    backend.set_text("ok")
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS, "tool_choice": "required",
                                         "messages": [{"role": "user", "content": "x"}]})
    assert "MUST call at least one tool" in backend.requests[-1].content


def test_tool_choice_none_disables_tools(make_client, backend):
    backend.set_text("plain")
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS, "tool_choice": "none",
                                         "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].content == "x"


def test_specific_function_choice(make_client, backend):
    backend.set_text("ok")
    c = make_client()
    c.post("/v1/chat/completions", json={
        "model": "gpt-o3-mini", "tools": TOOLS,
        "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        "messages": [{"role": "user", "content": "x"}]})
    assert 'MUST call the tool named "get_time"' in backend.requests[-1].content


def test_legacy_functions(make_client, backend):
    backend.set_text('<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>')
    c = make_client()
    r = c.post("/v1/chat/completions", json={
        "model": "gpt-o3-mini",
        "functions": [{"name": "get_weather", "description": "w", "parameters": {"type": "object"}}],
        "messages": [{"role": "user", "content": "x"}]})
    d = r.json()["choices"][0]
    assert d["finish_reason"] == "function_call"
    assert d["message"]["function_call"]["name"] == "get_weather"


def test_parallel_tool_calls_off(make_client, backend):
    backend.set_text('<tool_call>{"name":"get_weather","arguments":{}}</tool_call>'
                     '<tool_call>{"name":"get_time","arguments":{}}</tool_call>')
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "tools": TOOLS,
                                             "parallel_tool_calls": False,
                                             "messages": [{"role": "user", "content": "x"}]})
    assert len(r.json()["choices"][0]["message"]["tool_calls"]) == 1


def test_parser_handles_split_tag_and_fence():
    p = ToolStreamParser({"get_weather"})
    events = []
    for chunk in ['hello <tool', '_call>```json\n{"name":"get_weather",', '"arguments":"{}"}\n```</tool_call> bye']:
        events += p.feed(chunk)
    events += p.finish()
    kinds = [k for k, _ in events]
    assert "tool_call" in kinds
    assert any(k == "text" and "hello" in v for k, v in events)


def test_parse_tool_call_nested_function_form():
    tc = parse_tool_call('{"type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":\\"A\\"}"}}',
                         {"get_weather"})
    assert tc and tc.name == "get_weather" and json.loads(tc.arguments) == {"city": "A"}
