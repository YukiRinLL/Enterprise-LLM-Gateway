"""引擎：并发控制、重试、stop/max_tokens/工具调用/JSON 模式处理。

对外只暴露两个入口：
    engine.stream(spec) -> 异步迭代 ("text"|"reasoning", str) / ("tool_call", ToolCall) / ("done", Result)
    engine.run(spec)    -> Result
"""
import asyncio
import time
from typing import AsyncIterator, List, Optional, Tuple

from .backend import Backend, GenRequest
from .config import Config
from .errors import BackendError, RateLimited
from .logs import clip, logger
from .prompt import ToolStreamParser, build_prompt, clean_json_text
from .spec import ChatSpec, Result, ToolCall, char_weight, estimate_tokens


class StopFilter:
    """在流式文本中截断 stop 序列；为避免把 stop 的前半段先吐出去，会保留尾部若干字符。"""

    def __init__(self, stops: List[str]):
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.hit: Optional[str] = None

    def feed(self, s: str) -> str:
        if not self.stops:
            return s
        if self.hit:
            return ""
        self.buf += s
        best = None
        for st in self.stops:
            i = self.buf.find(st)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, st)
        if best:
            out, self.buf, self.hit = self.buf[:best[0]], "", best[1]
            return out
        if self.hold <= 0:
            out, self.buf = self.buf, ""
            return out
        if len(self.buf) <= self.hold:
            return ""
        out, self.buf = self.buf[:-self.hold], self.buf[-self.hold:]
        return out

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return "" if self.hit else out


class LimitFilter:
    """按估算 token 数截断。"""

    def __init__(self, max_tokens: Optional[int]):
        self.max = max_tokens
        self.used = 0.0
        self.hit = False

    def feed(self, s: str) -> str:
        if self.max is None:
            return s
        if self.hit:
            return ""
        out = []
        for ch in s:
            w = char_weight(ch)
            if self.used + w > self.max + 1e-9:
                self.hit = True
                break
            self.used += w
            out.append(ch)
        return "".join(out)


class Engine:
    def __init__(self, cfg: Config, backend: Backend):
        self.cfg = cfg
        self.backend = backend
        self._sem = asyncio.Semaphore(cfg.concurrency)
        self.inflight = 0
        self.waiting = 0

    # ------------------------------------------------------------------ #
    async def _acquire(self):
        self.waiting += 1
        try:
            await asyncio.wait_for(self._sem.acquire(), timeout=self.cfg.queue_timeout)
        except asyncio.TimeoutError:
            raise RateLimited("网关繁忙，排队超时，请稍后重试")
        finally:
            self.waiting -= 1
        self.inflight += 1

    def _release(self):
        self.inflight -= 1
        self._sem.release()

    async def _backend_events(self, greq: GenRequest):
        """带重试的后端事件流；只有在尚未产出任何事件时才会重试。"""
        attempt = 0
        while True:
            produced = False
            try:
                async for ev in self.backend.generate(greq):
                    produced = True
                    yield ev
                return
            except BackendError as e:
                if produced or not e.retryable or attempt >= self.cfg.retries:
                    raise
                attempt += 1
                logger.warning("后端失败(%s)，第 %d 次重试", e.message, attempt)
                await asyncio.sleep(min(2.0, 0.5 * attempt))

    # ------------------------------------------------------------------ #
    async def stream(self, spec: ChatSpec) -> AsyncIterator[Tuple[str, object]]:
        prompt = build_prompt(spec)
        if not prompt:
            from .errors import InvalidRequest
            raise InvalidRequest("messages 不能为空", param="messages")
        logger.info("引擎: model=%s->%s reasoning=%s search=%s tools=%d files=%d json=%s stop=%s max_tokens=%s 忽略参数=%s",
                    spec.model, spec.site_model, spec.reasoning, spec.search, len(spec.tools),
                    len(spec.files), bool(spec.json_mode), spec.stop, spec.max_tokens, spec.ignored)
        logger.info("最终 prompt(%d 字符): %s", len(prompt), clip(prompt))

        file_refs = await self.backend.upload_files(spec.files) if spec.files else []
        greq = GenRequest(content=prompt, model=spec.site_model, reasoning=spec.reasoning,
                          search=spec.search, temporary=self.cfg.temporary, files=file_refs)
        await self._acquire()
        t0 = time.time()
        res = Result(prompt_tokens=estimate_tokens(prompt))
        use_tools = bool(spec.tools) and spec.tool_choice != "none"
        parser = ToolStreamParser({t.name for t in spec.tools}) if use_tools else None
        stopf = StopFilter(spec.stop)
        limf = LimitFilter(spec.max_tokens)
        json_buf: List[str] = []
        backend_finish = "stop"
        halted = False

        def process_text(s: str) -> List[Tuple[str, object]]:
            """text -> (stop 过滤) -> (max_tokens 过滤)。"""
            out: List[Tuple[str, object]] = []
            s = stopf.feed(s)
            s = limf.feed(s)
            if s:
                res.text += s
                out.append(("text", s))
            return out

        try:
            agen = self._backend_events(greq)
            try:
                async for kind, data in agen:
                    if halted:
                        break
                    if kind == "reasoning":
                        res.reasoning += data
                        if self.cfg.expose_reasoning and data:
                            yield ("reasoning", data)
                        continue
                    if kind == "finish":
                        backend_finish = data
                        continue
                    if kind != "text":
                        continue
                    items = parser.feed(data) if parser else [("text", data)]
                    for k, v in items:
                        if halted:
                            break
                        if k == "tool_call":
                            res.tool_calls.append(v)
                            yield ("tool_call", v)
                            if not spec.parallel_tool_calls:
                                halted = True
                        elif spec.json_mode:
                            json_buf.append(v)
                        else:
                            for ev in process_text(v):
                                yield ev
                    if stopf.hit or limf.hit:
                        halted = True
            finally:
                await agen.aclose()

            tail = parser.finish() if parser else []
            for k, v in tail:
                if k == "tool_call":
                    if halted and not spec.parallel_tool_calls:
                        continue
                    res.tool_calls.append(v)
                    yield ("tool_call", v)
                elif spec.json_mode:
                    json_buf.append(v)
                elif not halted:
                    for ev in process_text(v):
                        yield ev
            if spec.json_mode:
                cleaned = clean_json_text("".join(json_buf))
                cleaned = limf.feed(cleaned) if spec.max_tokens else cleaned
                if cleaned:
                    res.text += cleaned
                    yield ("text", cleaned)
            elif not halted:
                rest = stopf.flush()
                if rest:
                    rest = limf.feed(rest)
                    if rest:
                        res.text += rest
                        yield ("text", rest)
        finally:
            self._release()

        if res.tool_calls:
            res.finish = "tool_calls"
        elif limf.hit or backend_finish == "length":
            res.finish = "length"
        else:
            res.finish = "stop"
        res.stop_sequence = stopf.hit
        res.completion_tokens = estimate_tokens(res.text) + sum(
            estimate_tokens(t.name + t.arguments) for t in res.tool_calls)
        res.reasoning_tokens = estimate_tokens(res.reasoning)
        logger.info("完成: finish=%s 耗时=%.2fs 回复=%s tool_calls=%s", res.finish, time.time() - t0,
                    clip(res.text), [(t.name, t.arguments) for t in res.tool_calls])
        yield ("done", res)

    async def run(self, spec: ChatSpec) -> Result:
        final: Optional[Result] = None
        async for kind, data in self.stream(spec):
            if kind == "done":
                final = data  # type: ignore[assignment]
        assert final is not None
        return final
