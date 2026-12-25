"""OpenAI /v1/chat/completions 非流式测试。"""
import json


def test_basic_chat(make_client, backend):
    backend.set_text("Hi there!")
    c = make_client()
    r = c.post("/v1/chat/completions", json={
        "model": "gpt-o3-mini", "messages": [{"role": "user", "content": "Hello"}]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["object"] == "chat.completion"
    assert d["model"] == "gpt-o3-mini"
    assert d["choices"][0]["message"]["content"] == "Hi there!"
    assert d["choices"][0]["finish_reason"] == "stop"
    assert d["usage"]["total_tokens"] > 0
    assert backend.requests[0].content == "Hello"          # 单条 user 原样传递
    assert backend.requests[0].model == "gpt-o3-mini"


def test_model_mapping_and_fallback(make_client, backend):
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "glm-5.3",
                                         "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].model == "glm"
    c.post("/v1/chat/completions", json={"model": "totally-unknown",
                                         "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].model == "gpt-o3-mini"      # 默认回退


def test_strict_models(make_client, backend):
    c = make_client(strict_models=True)
    r = c.post("/v1/chat/completions", json={"model": "nope",
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_multi_message_prompt_flattening(make_client, backend):
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]})
    prompt = backend.requests[-1].content
    assert "[System]\nBe concise." in prompt
    assert "[User]\nHi" in prompt
    assert "[Assistant]\nHello" in prompt
    assert "[User]\nHow are you?" in prompt


def test_stop_sequence_non_stream(make_client, backend):
    backend.set_text("The answer is 42. Extra stuff")
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "stop": ["."],
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.json()["choices"][0]["message"]["content"] == "The answer is 42"


def test_max_tokens_truncation(make_client, backend):
    backend.set_text("abcdefghij" * 100)
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "max_tokens": 5,
                                             "messages": [{"role": "user", "content": "x"}]})
    d = r.json()
    assert d["choices"][0]["finish_reason"] == "length"
    assert len(d["choices"][0]["message"]["content"]) <= 20


def test_n_choices(make_client, backend):
    backend.set_text("same")
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "n": 3,
                                             "messages": [{"role": "user", "content": "x"}]})
    d = r.json()
    assert len(d["choices"]) == 3
    assert [ch["index"] for ch in d["choices"]] == [0, 1, 2]


def test_json_mode_cleans_fence(make_client, backend):
    backend.set_text('```json\n{"a": 1}\n```')
    c = make_client()
    r = c.post("/v1/chat/completions", json={
        "model": "gpt-o3-mini", "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": "x"}]})
    content = r.json()["choices"][0]["message"]["content"]
    assert json.loads(content) == {"a": 1}


def test_reasoning_content_exposed(make_client, backend):
    backend.script = [("reasoning", "thinking..."), ("text", "answer"), ("finish", "stop")]
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o1", "reasoning_effort": "high",
                                             "messages": [{"role": "user", "content": "x"}]})
    msg = r.json()["choices"][0]["message"]
    assert msg["content"] == "answer"
    assert msg["reasoning_content"] == "thinking..."
    assert backend.requests[-1].reasoning == "high"


def test_reasoning_hidden(make_client, backend):
    backend.script = [("reasoning", "thinking..."), ("text", "answer"), ("finish", "stop")]
    c = make_client(expose_reasoning=False)
    r = c.post("/v1/chat/completions", json={"model": "gpt-o1",
                                             "messages": [{"role": "user", "content": "x"}]})
    msg = r.json()["choices"][0]["message"]
    assert "reasoning_content" not in msg


def test_search_suffix_and_header(make_client, backend):
    c = make_client()
    c.post("/v1/chat/completions", json={"model": "gpt-o3-mini:online",
                                         "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].search is True
    assert backend.requests[-1].model == "gpt-o3-mini"
    c.post("/v1/chat/completions", headers={"X-Gateway-Search": "1"},
           json={"model": "gpt-o3-mini", "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].search is True


def test_reasoning_header_override(make_client, backend):
    c = make_client()
    c.post("/v1/chat/completions", headers={"X-Gateway-Reasoning": "low"},
           json={"model": "gpt-o3-mini", "messages": [{"role": "user", "content": "x"}]})
    assert backend.requests[-1].reasoning == "low"


def test_content_parts_text(make_client, backend):
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    assert r.status_code == 200
    assert backend.requests[-1].content == "ab"


def test_image_part_error_policy(make_client, backend):
    c = make_client(image_policy="error")
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported_content"


def test_image_part_placeholder(make_client, backend):
    c = make_client(image_policy="placeholder")
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "look: "},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
    assert r.status_code == 200
    assert "omitted" in backend.requests[-1].content


def test_image_part_uploaded_by_default(make_client, backend):
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "what is this? "},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
    assert r.status_code == 200, r.text
    assert len(backend.uploads) == 1 and len(backend.uploads[0]) == 1
    f = backend.uploads[0][0]
    assert f.name == "image.png" and f.mime == "image/png" and f.data == b"\x89PNG\r\n\x1a\n"
    assert backend.requests[-1].files[0]["name"] == "image.png"
    assert "[attached image: image.png]" in backend.requests[-1].content


def test_empty_messages_400(make_client, backend):
    c = make_client()
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": []})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_api_key_enforcement(make_client, backend):
    c = make_client(api_keys=["secret"])
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini",
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401
    r = c.post("/v1/chat/completions", headers={"Authorization": "Bearer secret"},
               json={"model": "gpt-o3-mini", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200


def test_backend_error_returns_502(make_client, backend):
    backend.fail_times = 5
    c = make_client(retries=0)
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini",
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "server_error"


def test_retry_then_success(make_client, backend):
    backend.fail_retryable = True
    backend.fail_times = 1
    c = make_client(retries=1)
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini",
                                             "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert len(backend.requests) == 2


def test_models_endpoints(make_client, backend):
    c = make_client()
    r = c.get("/v1/models")
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()["data"]}
    assert "gpt-o3-mini" in ids and "claude-5.5-sonnet" in ids
    assert c.get("/v1/models/gpt-o3-mini").json()["id"] == "gpt-o3-mini"
    assert c.get("/v1/models/does-not-exist").status_code == 404
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/v1/embeddings").status_code in (501, 405)


def test_unsupported_endpoint_error_shape(make_client, backend):
    c = make_client()
    r = c.post("/v1/embeddings", json={"input": "x", "model": "gpt-o3-mini"})
    assert r.status_code == 501
    assert r.json()["error"]["code"] == "unsupported_endpoint"


def test_request_id_header(make_client, backend):
    c = make_client()
    r = c.get("/v1/models", headers={"X-Request-Id": "my-req-1"})
    assert r.headers["x-request-id"] == "my-req-1"
