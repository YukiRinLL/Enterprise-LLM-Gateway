"""引擎层测试：停用词/截断、并发、排队、重试策略，以及 PlaywrightBackend 的 SSE 解析。"""
import asyncio

import pytest

from gateway.backend import PlaywrightBackend, GenRequest
from gateway.config import Config
from gateway.engine import Engine, StopFilter
from gateway.errors import BackendError, RateLimited
from gateway.spec import ChatSpec, Msg

from conftest import FakeBackend


def _spec(**kw):
    base = dict(model="gpt-o3-mini", site_model="gpt-o3-mini", messages=[Msg("user", "hi")])
    base.update(kw)
    return ChatSpec(**base)


async def test_non_retryable_error_not_retried():
    b = FakeBackend()
    b.fail_times = 1
    b.fail_retryable = False
    eng = Engine(Config(retries=3), b)
    with pytest.raises(BackendError):
        await eng.run(_spec())
    assert len(b.requests) == 1


async def test_retryable_error_retried_up_to_limit():
    b = FakeBackend()
    b.fail_times = 5
    b.fail_retryable = True
    eng = Engine(Config(retries=2), b)
    with pytest.raises(BackendError):
        await eng.run(_spec())
    assert len(b.requests) == 3


async def test_concurrency_limit_and_queue_timeout():
    b = FakeBackend()
    b.set_text("ok")
    b.delay = 0.2
    eng = Engine(Config(concurrency=1, queue_timeout=0.05), b)

    async def one():
        return await eng.run(_spec())

    results = await asyncio.gather(one(), one(), return_exceptions=True)
    assert any(isinstance(r, RateLimited) for r in results)
    assert any(not isinstance(r, Exception) for r in results)
    assert eng.inflight == 0


async def test_events_include_reasoning_text_done():
    b = FakeBackend()
    b.script = [("reasoning", "r"), ("text", "t"), ("finish", "stop")]
    eng = Engine(Config(), b)
    kinds = [k async for k, _ in eng.stream(_spec())]
    assert kinds == ["reasoning", "text", "done"]


def test_stop_filter_holds_prefix_across_chunks():
    f = StopFilter(["STOP"])
    out = f.feed("abS") + f.feed("TO") + f.feed("Pxyz")
    assert out == "ab"
    assert f.hit == "STOP"


def test_stop_filter_flush_when_no_hit():
    f = StopFilter(["XYZ"])
    out = f.feed("hello")
    assert out == "hel"          # 保留末尾 2 字符以防停用词被拆开
    assert f.flush() == "lo"


def test_platform_backend_parse_sse_events():
    fb = PlaywrightBackend(Config())
    evs = list(fb._parse_sse('event: message\ndata: {"json":{"type":"text-delta","delta":"hi"}}'))
    assert ("text", "hi") in evs
    evs = list(fb._parse_sse('event: message\ndata: {"json":{"type":"reasoning-delta","delta":"why"}}'))
    assert ("reasoning", "why") in evs
    evs = list(fb._parse_sse('event: message\ndata: {"json":{"type":"finish","finishReason":"length"}}'))
    assert ("finish", "length") in evs
    assert ("__return__", "") in list(fb._parse_sse("event: return\ndata: "))
    with pytest.raises(BackendError):
        list(fb._parse_sse('event: message\ndata: {"json":{"type":"error","errorText":"boom"}}'))
    with pytest.raises(BackendError):
        list(fb._parse_sse("event: serialized-error\ndata: bad"))


def test_platform_backend_unknown_event_logged_not_crashing():
    fb = PlaywrightBackend(Config())
    assert list(fb._parse_sse('event: message\ndata: {"json":{"type":"brand-new","x":1}}')) == []
