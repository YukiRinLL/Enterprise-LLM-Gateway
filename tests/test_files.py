"""文件/图片上传相关测试。"""
import base64
import json

import pytest

from gateway.backend import PlaywrightBackend
from gateway.config import Config
from gateway.spec import FileInput

PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def test_anthropic_image_and_document(make_client, backend):
    c = make_client()
    r = c.post("/v1/messages", json={
        "model": "claude-5.5-sonnet", "max_tokens": 100,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                            "data": base64.b64encode(b"%PDF-1.4").decode()}, "title": "a.pdf"},
        ]}]})
    assert r.status_code == 200, r.text
    files = backend.uploads[-1]
    names = [f.name for f in files]
    assert "image.png" in names and "a.pdf" in names
    assert len(backend.requests[-1].files) == 2
    prompt = backend.requests[-1].content
    assert "[attached image: image.png]" in prompt and "describe" in prompt


def test_responses_input_image_and_file(make_client, backend):
    c = make_client()
    r = c.post("/v1/responses", json={
        "model": "gpt-o3-mini", "input": [
            {"role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_B64}"},
                {"type": "input_file", "filename": "notes.txt", "file_data": "data:text/plain;base64,aGVsbG8="},
            ]}]})
    assert r.status_code == 200, r.text
    files = backend.uploads[-1]
    assert {f.name for f in files} == {"image.png", "notes.txt"}
    assert any(f.data == b"hello" for f in files)


def test_max_file_size_error(make_client, backend):
    big = base64.b64encode(b"x" * (2 * 1024 * 1024)).decode()
    c = make_client(max_file_mb=1)
    r = c.post("/v1/chat/completions", json={"model": "gpt-o3-mini", "messages": [
        {"role": "user", "content": [{"type": "input_file", "filename": "big.bin",
                                      "file_data": f"data:application/octet-stream;base64,{big}"}]}]})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "file_too_large"


async def test_platform_backend_upload_flow_and_cache(monkeypatch):
    fb = PlaywrightBackend(Config())
    presigned_calls = []
    puts = []

    class FakePage:
        def is_closed(self):
            return False

        async def evaluate(self, js, args):
            presigned_calls.append(json.loads(args[1]))
            metas = presigned_calls[-1]["files"]
            return {"status": 200, "text": json.dumps(
                [{"name": m["name"], "id": f"id_{i}", "url": f"https://storage.example/{i}"}
                 for i, m in enumerate(metas)])}

    fb.page = FakePage()

    async def fake_put(client_or_url, url, f):
        puts.append((url, f.name, f.mime, len(f.data)))

    # _put_bytes 是实例方法，直接替换
    async def _put_bytes(url, f):
        puts.append((url, f.name, f.mime, len(f.data)))
    monkeypatch.setattr(fb, "_put_bytes", _put_bytes)

    f1 = FileInput("a.png", b"\x89PNGdata", "image/png")
    refs = await fb.upload_files([f1])
    assert refs == [{"name": "a.png", "id": "id_0"}]
    assert presigned_calls[0] == {"files": [{"name": "a.png", "size": 8}]}
    assert puts == [("https://storage.example/0", "a.png", "image/png", 8)]

    # 同样的内容命中缓存，不再预签名/上传
    refs2 = await fb.upload_files([f1])
    assert refs2 == refs
    assert len(presigned_calls) == 1 and len(puts) == 1


async def test_platform_backend_upload_multiple(monkeypatch):
    fb = PlaywrightBackend(Config())

    class FakePage:
        def is_closed(self):
            return False

        async def evaluate(self, js, args):
            metas = json.loads(args[1])["files"]
            return {"status": 200, "text": json.dumps(
                [{"name": m["name"], "id": f"id{i}", "url": f"u{i}"} for i, m in enumerate(metas)])}

    fb.page = FakePage()
    puts = []

    async def _put_bytes(url, f):
        puts.append(url)
    monkeypatch.setattr(fb, "_put_bytes", _put_bytes)

    refs = await fb.upload_files([FileInput("a.txt", b"1", "text/plain"),
                                  FileInput("b.txt", b"2", "text/plain")])
    assert [r["id"] for r in refs] == ["id0", "id1"]
    assert puts == ["u0", "u1"]
