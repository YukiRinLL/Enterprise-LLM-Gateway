"""旧版 /v1/completions、Responses API、Anthropic Messages 测试。"""
import json


# ---------------------------------------------------------------- completions
def test_legacy_completions(make_client, backend):
    backend.set_text("completed text")
    c = make_client()
    r = c.post("/v1/completions", json={"model": "gpt-o3-mini", "prompt": "Say hi"})
    assert r.status_code == 200
    d = r.json()
    assert d["object"] == "text_completion"
    assert d["choices"][0]["text"] == "completed text"
    assert backend.requests[-1].content == "Say hi"


def test_legacy_completions_echo_and_stream(make_client, backend):
    backend.set_text(" world")
    c = make_client()
    r = c.post("/v1/completions", json={"model": "gpt-o3-mini", "prompt": "hi", "echo": True,
                                        "stream": True, "stream_options": {"include_usage": True}})
    assert r.status_code == 200
    texts = []
    usage = None
    for line in r.text.splitlines():
        if line.startswith("data: ") and line[6:] != "[DONE]":
            o = json.loads(line[6:])
            if o.get("choices"):
                texts.append(o["choices"][0]["text"])
            if o.get("usage"):
                usage = o["usage"]
    assert "".join(texts) == "hi world"
    assert usage and usage["total_tokens"] > 0


def test_legacy_completions_prompt_list_stream_rejected(make_client, backend):
    backend.set_text("x")
    c = make_client()
    r = c.post("/v1/completions", json={"model": "gpt-o3-mini", "prompt": ["a", "b"], "stream": True})
    assert r.status_code == 400


def test_legacy_completions_prompt_list_n(make_client, backend):
    backend.set_text("x")
    c = make_client()
    r = c.post("/v1/completions", json={"model": "gpt-o3-mini", "prompt": ["a", "b"], "n": 2})
    assert r.status_code == 200
    assert len(r.json()["choices"]) == 4


# ------------------------------------------------------------------ responses
def test_responses_basic(make_client, backend):
    backend.set_text("Hello!")
    c = make_client()
    r = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "Hi",
                                      "instructions": "system prompt here"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["object"] == "response" and d["status"] == "completed"
    msg = [o for o in d["output"] if o["type"] == "message"][0]
    assert msg["content"][0]["text"] == "Hello!"
    assert d["usage"]["output_tokens"] > 0
    assert "system prompt here" in backend.requests[-1].content


def test_responses_previous_response_id(make_client, backend):
    backend.set_text("first answer")
    c = make_client()
    r1 = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "q1"})
    rid = r1.json()["id"]
    r2 = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "q2",
                                       "previous_response_id": rid})
    assert r2.status_code == 200
    prompt = backend.requests[-1].content
    assert "q1" in prompt and "first answer" in prompt and "q2" in prompt


def test_responses_previous_not_found(make_client, backend):
    c = make_client()
    r = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "q",
                                      "previous_response_id": "resp_missing"})
    assert r.status_code == 404


def test_responses_function_call_roundtrip(make_client, backend):
    tools = [{"type": "function", "name": "get_weather", "description": "w",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    backend.set_text('<tool_call>{"name":"get_weather","arguments":{"city":"NY"}}</tool_call>')
    c = make_client()
    r = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "weather", "tools": tools})
    d = r.json()
    fc = [o for o in d["output"] if o["type"] == "function_call"][0]
    assert fc["name"] == "get_weather" and json.loads(fc["arguments"]) == {"city": "NY"}
    rid = d["id"]
    backend.set_text("It is sunny.")
    r2 = c.post("/v1/responses", json={"model": "gpt-o3-mini", "previous_response_id": rid,
                                       "tools": tools, "input": [
                                           {"type": "function_call_output", "call_id": fc["call_id"],
                                            "output": "sunny"}]})
    assert r2.status_code == 200
    assert "sunny" in backend.requests[-1].content


def test_responses_stream(make_client, backend):
    backend.set_text("streamed")
    c = make_client()
    r = c.post("/v1/responses", json={"model": "gpt-o3-mini", "input": "hi", "stream": True})
    assert r.status_code == 200
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    names = [e["type"] for e in events]
    assert "response.created" in names
    assert "response.output_text.delta" in names
    assert names[-1] == "response.completed"
    text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert text == "streamed"


def test_responses_json_schema_format(make_client, backend):
    backend.set_text('Here: {"ok": true}')
    c = make_client()
    r = c.post("/v1/responses", json={
        "model": "gpt-o3-mini", "input": "hi",
        "text": {"format": {"type": "json_schema", "name": "x",
                            "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}}}})
    assert r.status_code == 200
    assert '"ok"' in backend.requests[-1].content
    msg = [o for o in r.json()["output"] if o["type"] == "message"][0]
    assert json.loads(msg["content"][0]["text"]) == {"ok": True}


# ------------------------------------------------------------------ anthropic
def test_anthropic_messages_basic(make_client, backend):
    backend.set_text("Anthropic reply")
    c = make_client()
    r = c.post("/v1/messages", json={
        "model": "claude-5.5-sonnet", "max_tokens": 100, "system": "Be nice",
        "messages": [{"role": "user", "content": "Hello"}]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["type"] == "message" and d["role"] == "assistant"
    assert d["content"][0]["text"] == "Anthropic reply"
    assert d["stop_reason"] == "end_turn"
    assert backend.requests[-1].model == "claude-sonnet"
    assert "Be nice" in backend.requests[-1].content


def test_anthropic_requires_max_tokens(make_client, backend):
    c = make_client()
    r = c.post("/v1/messages", json={"model": "claude-5.5-sonnet",
                                     "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
    assert r.json()["type"] == "error"


def test_anthropic_tool_use(make_client, backend):
    backend.set_text('<tool_call>{"name":"get_weather","arguments":{"city":"LA"}}</tool_call>')
    c = make_client()
    r = c.post("/v1/messages", json={
        "model": "claude-opus", "max_tokens": 100,
        "tools": [{"name": "get_weather", "description": "w",
                   "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": "weather?"}]})
    d = r.json()
    assert d["stop_reason"] == "tool_use"
    tu = [b for b in d["content"] if b["type"] == "tool_use"][0]
    assert tu["name"] == "get_weather" and tu["input"] == {"city": "LA"}


def test_anthropic_tool_result_flow(make_client, backend):
    backend.set_text("Done.")
    c = make_client()
    c.post("/v1/messages", json={
        "model": "claude-opus", "max_tokens": 100,
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "LA"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"}]},
        ]})
    prompt = backend.requests[-1].content
    assert "Sunny" in prompt and "Tool result" in prompt


def test_anthropic_stream(make_client, backend):
    backend.set_text("hello there")
    c = make_client()
    r = c.post("/v1/messages", json={"model": "claude-5.5-sonnet", "max_tokens": 50, "stream": True,
                                     "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    events = []
    for block in r.text.split("\n\n"):
        lines = [l for l in block.splitlines() if l.startswith(("event:", "data:"))]
        if not lines:
            continue
        ev = [l[6:].strip() for l in lines if l.startswith("event:")][0]
        data = json.loads([l[5:].strip() for l in lines if l.startswith("data:")][0])
        events.append((ev, data))
    names = [e for e, _ in events]
    assert names[0] == "message_start" and names[-1] == "message_stop"
    text = "".join(d["delta"].get("text", "") for e, d in events if e == "content_block_delta")
    assert text == "hello there"
    assert events[-2][1]["delta"]["stop_reason"] == "end_turn"


def test_anthropic_count_tokens(make_client, backend):
    c = make_client()
    r = c.post("/v1/messages/count_tokens", json={
        "model": "claude-5.5-sonnet", "messages": [{"role": "user", "content": "hello world"}]})
    assert r.status_code == 200
    assert r.json()["input_tokens"] > 0


def test_anthropic_error_shape(make_client, backend):
    c = make_client(api_keys=["k"])
    r = c.post("/v1/messages", json={"model": "claude-5.5-sonnet", "max_tokens": 10,
                                     "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401
    assert r.json()["type"] == "error"
    assert r.json()["error"]["type"] == "authentication_error"
