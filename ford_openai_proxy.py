"""
把 https://www.llm.ford.com (FordLLM) 封装成 OpenAI 兼容 API。

原理：
  1. 用 Playwright 持久化浏览器配置 (browser_profile/) 保存你的 SSO 登录态；
  2. 在已登录的页面内用 fetch 调用站点自身的 tRPC 接口：
       POST /api/trpc/generation.create      -> 发起生成，得到 generationId
       GET  /api/trpc/generation.subscribe   -> SSE 流式返回 text-delta
  3. 转换成 OpenAI 的 /v1/chat/completions (含 stream) 与 /v1/models。

环境变量：
  FORD_LLM_DEFAULT_MODEL  默认模型，默认 gpt-o3-mini
  FORD_LLM_HEADLESS       1 则无头运行（需已登录过，登录态保存在 browser_profile）
  FORD_LLM_TEMPORARY      1(默认) 使用临时对话，不在网站历史里留记录；0 则保留
  FORD_LLM_API_KEY        设置后，客户端必须带 Authorization: Bearer <该值>
  PORT                    监听端口，默认 8000
"""
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Union
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE_DIR = os.path.join(HERE, "browser_profile")
BASE = "https://www.llm.ford.com"

# --------------------------------------------------------------------------- #
# 日志：同时输出到控制台和 logs/gateway.log
# --------------------------------------------------------------------------- #
LOG_DIR = os.path.join(HERE, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_LEVEL = os.environ.get("FORD_LLM_LOG_LEVEL", "INFO").upper()

logger = logging.getLogger("fordllm")
if not logger.handlers:
    logger.setLevel(LOG_LEVEL)
    _fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    _fh = logging.FileHandler(os.path.join(LOG_DIR, "gateway.log"), encoding="utf-8")
    _fh.setFormatter(_fmt)
    _sh = logging.StreamHandler()
    _sh.setFormatter(_fmt)
    logger.addHandler(_fh)
    logger.addHandler(_sh)
    logger.propagate = False

DEFAULT_MODEL = os.environ.get("FORD_LLM_DEFAULT_MODEL", "gpt-o3-mini")
HEADLESS = os.environ.get("FORD_LLM_HEADLESS", "0") == "1"
TEMPORARY = os.environ.get("FORD_LLM_TEMPORARY", "1") == "1"
API_KEY = os.environ.get("FORD_LLM_API_KEY", "")

# 站点内部模型名（从前端配置中得到），/v1/models 返回这些
KNOWN_MODELS = [
    "gpt-6.1-terra", "gpt-o3-mini", "gpt-o1", "gpt-astra", "gpt-code",
    "claude-5.5-sonnet", "claude-sonnet", "claude-opus",
    "muse-spark", "glm-5.3", "deepseek-v4.1-flash", "gemini-flash",
]


# --------------------------------------------------------------------------- #
# 浏览器会话
# --------------------------------------------------------------------------- #
class FordSession:
    def __init__(self):
        self.pw = None
        self.ctx = None
        self.page = None
        self.streams: Dict[str, asyncio.Queue] = {}
        self.lock = asyncio.Lock()

    async def start(self):
        self.pw = await async_playwright().start()
        self.ctx = await self.pw.chromium.launch_persistent_context(
            PROFILE_DIR, headless=HEADLESS, no_viewport=True
        )
        self.page = self.ctx.pages[0] if self.ctx.pages else await self.ctx.new_page()
        await self.page.expose_function("__fordPush", self._push)
        await self.ensure_login()

    async def stop(self):
        try:
            if self.ctx:
                await self.ctx.close()
            if self.pw:
                await self.pw.stop()
        except Exception:
            pass

    def _push(self, rid: str, kind: str, data: str):
        q = self.streams.get(rid)
        if q is not None:
            q.put_nowait((kind, data))

    async def _logged_in(self) -> bool:
        try:
            if not self.page.url.startswith(BASE):
                await self.page.goto(BASE + "/", wait_until="domcontentloaded")
            url = BASE + "/api/trpc/conversation.list?batch=1&input=" + quote(
                json.dumps({"0": {"json": {"direction": "forward"}}})
            )
            status = await self.page.evaluate(
                "async u => (await fetch(u, {credentials:'include'})).status", url
            )
            return status == 200
        except Exception:
            return False

    async def ensure_login(self, timeout_s: int = 600):
        await self.page.goto(BASE + "/", wait_until="domcontentloaded")
        if await self._logged_in():
            print("[ford] 已登录。")
            return
        if HEADLESS:
            raise RuntimeError("未登录。请先用 FORD_LLM_HEADLESS=0 运行并手动登录一次。")
        print("[ford] 请在弹出的浏览器窗口中登录 FordLLM（点击 Sign in 并完成 Microsoft 登录）...")
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            await asyncio.sleep(3)
            if await self._logged_in():
                print("[ford] 登录成功。")
                return
        raise RuntimeError("等待登录超时")

    async def trpc_post(self, proc: str, payload: dict) -> Any:
        url = f"{BASE}/api/trpc/{proc}?batch=1"
        body = json.dumps({"0": {"json": payload}}, ensure_ascii=False)
        logger.info("→ tRPC %s 入参: %s", proc, json.dumps(payload, ensure_ascii=False))
        res = await self.page.evaluate(
            """async ([u, b]) => {
                const r = await fetch(u, {method:'POST', credentials:'include',
                    headers:{'content-type':'application/json'}, body:b});
                return {status:r.status, text:await r.text()};
            }""",
            [url, body],
        )
        logger.info("← tRPC %s 状态: %s", proc, res["status"])
        if res["status"] in (401, 403):
            raise PermissionError("登录已失效")
        try:
            data = json.loads(res["text"])[0]
        except Exception:
            logger.error("tRPC %s 返回异常 (HTTP %s): %s", proc, res["status"], res["text"][:300])
            raise RuntimeError(f"{proc} 返回异常 (HTTP {res['status']}): {res['text'][:300]}")
        if "error" in data:
            msg = data["error"].get("json", {}).get("message") or json.dumps(data["error"])[:300]
            logger.error("tRPC %s 失败: %s", proc, msg)
            raise RuntimeError(f"{proc} 失败: {msg}")
        return data["result"]["data"]["json"]

    async def generate(self, content: str, model: str, reasoning: str = "medium"):
        """发起一次生成并以异步生成器返回 text-delta 文本片段。"""
        logger.info(
            "generate 调用: model=%s reasoning=%s temporary=%s content=%s",
            model, reasoning, TEMPORARY, content[:500] + ("..." if len(content) > 500 else ""),
        )
        try:
            created = await self.trpc_post("generation.create", {
                "type": "new",
                "model": model,
                "content": content,
                "classification": "confidential",
                "files": [],
                "reasoning": reasoning,
                "search": False,
                "temporary": TEMPORARY,
            })
        except PermissionError:
            await self.ensure_login()
            created = await self.trpc_post("generation.create", {
                "type": "new", "model": model, "content": content,
                "classification": "confidential", "files": [],
                "reasoning": reasoning, "search": False, "temporary": TEMPORARY,
            })

        gen_id = created["generationId"]
        url = f"{BASE}/api/trpc/generation.subscribe?input=" + quote(
            json.dumps({"json": {"generationId": gen_id}}, separators=(",", ":"))
        )
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.streams[rid] = q

        js = """async ({url, rid}) => {
            try {
              const r = await fetch(url, {credentials:'include', headers:{Accept:'text/event-stream'}});
              if (!r.ok) { window.__fordPush(rid, 'error', 'HTTP ' + r.status); return; }
              const reader = r.body.getReader();
              const dec = new TextDecoder();
              while (true) {
                const {done, value} = await reader.read();
                if (done) break;
                window.__fordPush(rid, 'chunk', dec.decode(value, {stream:true}));
              }
              window.__fordPush(rid, 'end', '');
            } catch (e) { window.__fordPush(rid, 'error', String(e)); }
        }"""
        task = asyncio.create_task(self.page.evaluate(js, {"url": url, "rid": rid}))

        buf = ""
        finished = False
        try:
            while not finished:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=180)
                except asyncio.TimeoutError:
                    raise RuntimeError("等待模型响应超时")
                if kind == "error":
                    raise RuntimeError(f"流读取失败: {data}")
                if kind == "chunk":
                    buf += data.replace("\r\n", "\n")
                elif kind == "end":
                    finished = True
                while "\n\n" in buf:
                    raw, buf = buf.split("\n\n", 1)
                    event, datas = "message", []
                    for line in raw.split("\n"):
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            datas.append(line[5:].lstrip())
                    if event == "return":
                        finished = True
                        break
                    if event == "serialized-error":
                        raise RuntimeError("站点返回错误: " + "".join(datas)[:300])
                    if event != "message" or not datas:
                        continue
                    try:
                        msg = json.loads("\n".join(datas)).get("json", {})
                    except Exception:
                        continue
                    t = msg.get("type")
                    if t == "text-delta":
                        yield {"delta": msg.get("delta", "")}
                    elif t == "error":
                        raise RuntimeError("模型错误: " + str(msg.get("errorText") or msg)[:300])
                    elif t == "finish":
                        yield {"finish": msg.get("finishReason", "stop")}
        finally:
            self.streams.pop(rid, None)
            if not task.done():
                task.cancel()


session = FordSession()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await session.start()
    yield
    await session.stop()


app = FastAPI(title="FordLLM OpenAI Proxy", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# OpenAI 数据结构
# --------------------------------------------------------------------------- #
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Union[str, List[Dict[str, Any]], None] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = DEFAULT_MODEL
    messages: List[ChatMessage]
    stream: Optional[bool] = False
    reasoning_effort: Optional[str] = None


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in (None, "text"))


def build_prompt(messages: List[ChatMessage]) -> str:
    """网站每次生成只接收一条用户消息，所以把无状态的 OpenAI messages 压平成一段文本。"""
    msgs = [(m.role, text_of(m.content)) for m in messages if text_of(m.content)]
    if len(msgs) == 1 and msgs[0][0] == "user":
        return msgs[0][1]
    names = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}
    parts = [f"[{names.get(r, r)}]\n{t}" for r, t in msgs]
    return (
        "以下是完整的对话记录，请以 Assistant 身份直接回复最后一条 User 消息，"
        "不要复述记录、不要加角色前缀。\n\n" + "\n\n".join(parts)
    )


# 后端实际允许的有效模型 ID 映射表
MODEL_MAPPING = {
    "gpt-6.1-terra": "gpt",
    "gpt-o3-mini": "gpt-o3-mini",
    "gpt-o1": "gpt-o1",
    "gpt-astra": "gpt-astra",
    "gpt-code": "gpt-code",
    "claude-5.5-sonnet": "claude-sonnet",
    "claude-sonnet": "claude-sonnet",
    "claude-opus": "claude-opus",
    "muse-spark": "muse-spark",
    "glm-5.3": "glm",
    "deepseek-v4.1-flash": "deepseek",
    "gemini-flash": "gemini-flash",
}

def pick_model(name: str) -> str:
    if not name:
        return DEFAULT_MODEL
    return MODEL_MAPPING.get(name, DEFAULT_MODEL)


def check_auth(authorization: Optional[str]):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def err(status: int, message: str):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": "server_error", "code": None}})


# --------------------------------------------------------------------------- #
# 路由
# --------------------------------------------------------------------------- #
@app.get("/v1/models")
async def models(authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    now = int(time.time())
    return {"object": "list", "data": [
        {"id": m, "object": "model", "created": now, "owned_by": "fordllm"} for m in KNOWN_MODELS
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    logger.info(
        "收到 /v1/chat/completions: model=%s stream=%s reasoning_effort=%s 原始请求=%s",
        body.model, body.stream, body.reasoning_effort,
        json.dumps(body.model_dump(exclude_none=True), ensure_ascii=False),
    )
    prompt = build_prompt(body.messages)
    if not prompt:
        logger.warning("messages 为空，返回 400")
        return err(400, "messages 不能为空")
    model = pick_model(body.model)
    reasoning = body.reasoning_effort if body.reasoning_effort in ("low", "medium", "high") else "medium"
    logger.info("模型映射: %s -> %s, reasoning=%s, prompt 长度=%d", body.model, model, reasoning, len(prompt))
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    def chunk(delta: dict, finish=None):
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }, ensure_ascii=False) + "\n\n"

    if body.stream:
        gen = session.generate(prompt, model, reasoning)
        # 先取到第一个事件，这样出错时还能返回正常的 HTTP 错误码
        try:
            first = await gen.__anext__()
        except StopAsyncIteration:
            first = None
        except Exception as e:
            return err(502, str(e))

        async def stream():
            try:
                yield chunk({"role": "assistant", "content": ""})
                ev = first
                finish = "stop"
                while ev is not None:
                    if "delta" in ev and ev["delta"]:
                        yield chunk({"content": ev["delta"]})
                    if "finish" in ev:
                        finish = "length" if ev["finish"] == "length" else "stop"
                    try:
                        ev = await gen.__anext__()
                    except StopAsyncIteration:
                        ev = None
                yield chunk({}, finish)
            except Exception as e:
                yield "data: " + json.dumps({"error": {"message": str(e)}}, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    text, finish = "", "stop"
    try:
        async for ev in session.generate(prompt, model, reasoning):
            text += ev.get("delta", "")
            if "finish" in ev:
                finish = "length" if ev["finish"] == "length" else "stop"
    except Exception as e:
        return err(502, str(e))
    return {
        "id": cid, "object": "chat.completion", "created": created, "model": body.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


@app.get("/health")
async def health():
    return {"status": "ok", "logged_in": await session._logged_in()}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
