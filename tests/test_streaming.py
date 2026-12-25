"""Chat Completeions 流式测试。"""
import json


def _events(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            data = line[6:]
            if data == "[DONE]":
                out.append("[DONE]")
            else:
                out.append(json.loads(data))
    return out


def test_stream_basic(make_client, backend):
    backend.set_text("Hello world")
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "stream": True,
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    evs = _events(r)
    assert evs[-1] == "[DONE]"
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
    assert content == "Hello world"
    assert evs[0]["choices"][0]["delta"]["role"] == "assistant"
    finishes = [e["choices"][0]["finish_reason"] for e in evs if e != "[DONE]" and e["choices"]]
    assert finishes[-1] == "stop"


def test_stream_include_usage(make_client, backend):
    backend.set_text("hi")
    c = make_client()
    r = c.post("/v1/chat/completions", json={
        "model": "gpt-o3-mini", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "x"}]})
    evs = _events(r)
    usage_chunks = [e for e in evs if e != "[DONE]" and e.get("usage")]
    assert usage_chunks and usage_chunks[-1]["usage"]["total_tokens"] > 0


def test_stream_stop_sequence(make_client, backend):
    backend.script = [("text", "abcSTOPdef"), ("finish", "stop")]
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "stream": True, "stop": ["STOP"],
                                             "messages": [{"role": "user", "content": "x"}]})
    evs = _events(r)
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
    assert content == "abc"


def test_stream_reasoning(make_client, backend):
    backend.script = [("reasoning", "hmm"), ("text", "ok"), ("finish", "stop")]
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o1", "stream": True,
                                             "messages": [{"role": "user", "content": "x"}]})
    evs = _events(r)
    rc = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in evs if e != "[DONE]")
    ct = "".join(e["choices"][0]["delta"].get("content", "") for e in evs if e != "[DONE]")
    assert rc == "hmm" and ct == "ok"


def test_stream_error_before_first_event_is_http_error(make_client, backend):
    backend.fail_times = 5
    c = make_client(retries=0)
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "stream": True,
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 502


def test_stream_n_gt_1_rejected(make_client, backend):
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "n": 2, "stream": True,
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
