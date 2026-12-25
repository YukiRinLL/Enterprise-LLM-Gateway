"""后端：把一次「生成」变成异步事件流。

事件为 (kind, data) 元组：
    ("text", str)        回答文本增量
    ("reasoning", str)   思考/推理文本增量
    ("finish", str)      站点给出的 finishReason
"""
import asyncio
import hashlib
import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

from .config import BASE_URL, Config, HERE
from .errors import BackendError, BackendTimeout, InvalidRequest, LoginRequired
from .logs import clip, logger
from .spec import FileInput

PROFILE_DIR = os.path.join(HERE, "browser_profile")

Event = Tuple[str, str]


@dataclass
class GenRequest:
    content: str
    model: str                 # 站点内部模型 ID
    reasoning: str = "medium"  # low | medium | high
    search: bool = False
    temporary: bool = True
    files: List[Dict[str, str]] = field(default_factory=list)   # 已上传: [{name, id}]


class Backend:
    name = "abstract"

    async def start(self) -> None: ...
    async def stop(self) -> None: ...

    async def healthy(self) -> bool:
        return True

    async def upload_files(self, files: List[FileInput]) -> List[Dict[str, str]]:
        raise InvalidRequest("当前后端不支持文件/图片上传", code="unsupported_content")

    def generate(self, req: GenRequest) -> AsyncIterator[Event]:
        raise NotImplementedError


_JS_STREAM = """async ({url, rid}) => {
    const ac = new AbortController();
    (window.__gwAbort = window.__gwAbort || {})[rid] = ac;
    try {
      const r = await fetch(url, {credentials:'include', signal: ac.signal,
                                  headers:{Accept:'text/event-stream'}});
      if (!r.ok) { window.__gwPush(rid, 'error', 'HTTP ' + r.status); return; }
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        window.__gwPush(rid, 'chunk', dec.decode(value, {stream:true}));
      }
      window.__gwPush(rid, 'end', '');
    } catch (e) {
      if (ac.signal.aborted) window.__gwPush(rid, 'end', '');
      else window.__gwPush(rid, 'error', String(e));
    } finally { delete window.__gwAbort[rid]; }
}"""


class PlaywrightBackend(Backend):
    """用 Playwright 持久化登录态，在已登录页面里调用 Enterprise LLM 的 tRPC 接口。"""
    name = "gateway"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pw = None
        self.ctx = None
        self.page = None
        self.streams: Dict[str, asyncio.Queue] = {}
        self._login_lock = asyncio.Lock()
        self._unknown_types: Set[str] = set()
        self._file_cache: Dict[str, Dict[str, str]] = {}      # sha256(data) -> {name, id}

    # ---------------- 生命周期 ----------------
    async def start(self):
        from playwright.async_api import async_playwright
        self.pw = await async_playwright().start()
        self.ctx = await self.pw.chromium.launch_persistent_context(
            PROFILE_DIR, headless=self.cfg.headless, no_viewport=True)
        self.page = self.ctx.pages[0] if self.ctx.pages else await self.ctx.new_page()
        await self.page.expose_function("__gwPush", self._push)
        await self.ensure_login()

    async def stop(self):
        try:
            if self.ctx:
                await self.ctx.close()
            if self.pw:
                await self.pw.stop()
        except Exception:
            pass
        self.ctx = self.pw = self.page = None

    async def _recover(self):
        logger.warning("浏览器页面异常，尝试重启会话")
        await self.stop()
        await self.start()

    def _push(self, rid: str, kind: str, data: str):
        q = self.streams.get(rid)
        if q is not None:
            q.put_nowait((kind, data))

    # ---------------- 登录 ----------------
    async def _logged_in(self) -> bool:
        try:
            if not self.page.url.startswith(BASE_URL):
                await self.page.goto(BASE_URL + "/", wait_until="domcontentloaded")
            url = BASE_URL + "/api/trpc/conversation.list?batch=1&input=" + quote(
                json.dumps({"0": {"json": {"direction": "forward"}}}))
            status = await self.page.evaluate(
                "async u => (await fetch(u, {credentials:'include'})).status", url)
            return status == 200
        except Exception:
            return False

    async def healthy(self) -> bool:
        return await self._logged_in()

    async def ensure_login(self, timeout_s: int = 600):
        async with self._login_lock:
            await self.page.goto(BASE_URL + "/", wait_until="domcontentloaded")
            if await self._logged_in():
                logger.info("[gateway] 已登录。")
                return
            if self.cfg.headless:
                raise LoginRequired("未登录。请先用 GATEWAY_HEADLESS=0 运行并手动登录一次。")
            logger.warning("[gateway] 请在弹出的浏览器窗口中登录 Enterprise LLM（点击 Sign in 并完成 Microsoft 登录）...")
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                await asyncio.sleep(3)
                if await self._logged_in():
                    logger.info("[gateway] 登录成功。")
                    return
            raise LoginRequired("等待登录超时")

    # ---------------- tRPC ----------------
    async def trpc_post(self, proc: str, payload: dict) -> Any:
        url = f"{BASE_URL}/api/trpc/{proc}?batch=1"
        body = json.dumps({"0": {"json": payload}}, ensure_ascii=False)
        logger.info("→ tRPC %s 入参: %s", proc, clip(json.dumps(payload, ensure_ascii=False)))
        try:
            res = await self.page.evaluate(
                """async ([u, b]) => {
                    const r = await fetch(u, {method:'POST', credentials:'include',
                        headers:{'content-type':'application/json'}, body:b});
                    return {status:r.status, text:await r.text()};
                }""", [url, body])
        except Exception as e:
            raise BackendError(f"浏览器调用失败: {e}", retryable=True)
        logger.info("← tRPC %s 状态: %s", proc, res["status"])
        if res["status"] in (401, 403):
            raise PermissionError("登录已失效")
        try:
            data = json.loads(res["text"])[0]
        except Exception:
            logger.error("tRPC %s 返回异常 (HTTP %s): %s", proc, res["status"], res["text"][:300])
            raise BackendError(f"{proc} 返回异常 (HTTP {res['status']}): {res['text'][:300]}",
                               retryable=res["status"] >= 500 or res["status"] == 429)
        if "error" in data:
            msg = data["error"].get("json", {}).get("message") or json.dumps(data["error"])[:300]
            logger.error("tRPC %s 失败: %s", proc, msg)
            raise BackendError(f"{proc} 失败: {msg}")
        return data["result"]["data"]["json"]

    # ---------------- 生成 ----------------
    # ---------------- 文件上传 ----------------
    _JS_POST_JSON = """async ([u, b]) => {
        const r = await fetch(u, {method:'POST', credentials:'include',
            headers:{'content-type':'application/json'}, body:b});
        return {status:r.status, text:await r.text()};
    }"""

    async def _presigned(self, metas: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        body = json.dumps({"files": metas})
        try:
            res = await self.page.evaluate(self._JS_POST_JSON, ["/api/files/presigned", body])
        except Exception as e:
            raise BackendError(f"请求预签名失败: {e}", retryable=True)
        if res["status"] in (401, 403):
            raise PermissionError("登录已失效")
        if res["status"] != 200:
            raise BackendError(f"预签名失败 (HTTP {res['status']}): {res['text'][:200]}")
        try:
            return json.loads(res["text"])
        except Exception:
            raise BackendError(f"预签名返回异常: {res['text'][:200]}")

    async def _put_bytes(self, url: str, f: FileInput) -> None:
        import httpx
        headers = {"content-type": f.mime or "application/octet-stream", "x-goog-meta-name": f.name}
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.put(url, content=f.data, headers=headers)
        if r.status_code not in (200, 201):
            raise BackendError(f"上传文件 {f.name} 失败 (HTTP {r.status_code}): {r.text[:200]}", retryable=True)

    async def upload_files(self, files: List[FileInput]) -> List[Dict[str, str]]:
        refs: List[Dict[str, str]] = []
        pending: List[Tuple[str, FileInput]] = []
        for f in files:
            key = hashlib.sha256(f.data).hexdigest()
            if key in self._file_cache:
                refs.append(self._file_cache[key])
            else:
                pending.append((key, f))
        if not pending:
            return refs
        if self.page is None or self.page.is_closed():
            await self._recover()
        metas = [{"name": f.name, "size": len(f.data)} for _, f in pending]
        logger.info("上传文件: %s", [(f.name, len(f.data)) for _, f in pending])
        try:
            pres = await self._presigned(metas)
        except PermissionError:
            await self.ensure_login()
            try:
                pres = await self._presigned(metas)
            except PermissionError:
                raise LoginRequired("登录已失效，请重新登录")
        if not isinstance(pres, list) or len(pres) != len(pending):
            raise BackendError(f"预签名返回条目数不符: {str(pres)[:200]}")
        for (key, f), item in zip(pending, pres):
            await self._put_bytes(item["url"], f)
            ref = {"name": item.get("name", f.name), "id": item["id"]}
            self._file_cache[key] = ref
            refs.append(ref)
            logger.info("文件已上传: %s -> id=%s", f.name, item["id"])
        return refs

    async def _create(self, req: GenRequest) -> dict:
        payload = {
            "type": "new", "model": req.model, "content": req.content,
            "classification": "confidential", "files": req.files or [],
            "reasoning": req.reasoning, "search": req.search, "temporary": req.temporary,
        }
        try:
            return await self.trpc_post("generation.create", payload)
        except PermissionError:
            await self.ensure_login()
            try:
                return await self.trpc_post("generation.create", payload)
            except PermissionError:
                raise LoginRequired("登录已失效，请重新登录")

    async def generate(self, req: GenRequest) -> AsyncIterator[Event]:
        if self.page is None or self.page.is_closed():
            await self._recover()
        created = await self._create(req)
        gen_id = created["generationId"]
        url = f"{BASE_URL}/api/trpc/generation.subscribe?input=" + quote(
            json.dumps({"json": {"generationId": gen_id}}, separators=(",", ":")))
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.streams[rid] = q

        task = asyncio.create_task(self.page.evaluate(_JS_STREAM, {"url": url, "rid": rid}))

        def _done(t: asyncio.Task):
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                q.put_nowait(("error", str(exc)))
        task.add_done_callback(_done)

        buf = ""
        finished = False
        try:
            while not finished:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=self.cfg.request_timeout)
                except asyncio.TimeoutError:
                    raise BackendTimeout("等待模型响应超时", retryable=True)
                if kind == "error":
                    raise BackendError(f"流读取失败: {data}", retryable=True)
                if kind == "chunk":
                    buf += data.replace("\r\n", "\n")
                elif kind == "end":
                    finished = True
                while "\n\n" in buf:
                    raw, buf = buf.split("\n\n", 1)
                    for ev in self._parse_sse(raw):
                        if ev[0] == "__return__":
                            finished = True
                            break
                        yield ev
                    if finished:
                        break
        finally:
            self.streams.pop(rid, None)
            if not task.done():
                asyncio.ensure_future(self._abort(rid))
                task.cancel()

    async def _abort(self, rid: str):
        try:
            await self.page.evaluate(
                "rid => { const a = (window.__gwAbort||{})[rid]; if (a) a.abort(); }", rid)
        except Exception:
            pass

    def _parse_sse(self, raw: str):
        event, datas = "message", []
        for line in raw.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                datas.append(line[5:].lstrip())
        if event == "return":
            yield ("__return__", "")
            return
        if event == "serialized-error":
            raise BackendError("站点返回错误: " + "".join(datas)[:300])
        if event != "message" or not datas:
            return
        try:
            msg = json.loads("\n".join(datas)).get("json", {})
        except Exception:
            return
        t = msg.get("type")
        if t == "text-delta":
            yield ("text", msg.get("delta", ""))
        elif t == "reasoning-delta":
            yield ("reasoning", msg.get("delta", ""))
        elif t == "error":
            raise BackendError("模型错误: " + str(msg.get("errorText") or msg)[:300])
        elif t == "finish":
            yield ("finish", msg.get("finishReason", "stop"))
        elif t and t not in ("start", "start-step", "finish-step", "text-start", "text-end",
                             "reasoning-start", "reasoning-end"):
            if t not in self._unknown_types:
                self._unknown_types.add(t)
                logger.info("站点返回了未处理的事件类型 %s: %s", t, clip(json.dumps(msg, ensure_ascii=False)))
