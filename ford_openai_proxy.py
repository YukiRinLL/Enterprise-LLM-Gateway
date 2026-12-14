"""
An enterprise-grade API gateway that bridges web-authenticated LLM platforms with standard OpenAI-compatible interfaces.
"""
import asyncio
import json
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
BASE = os.environ.get("TARGET_LLM_URL", "https://www.llm.example.com")

DEFAULT_MODEL = os.environ.get("GATEWAY_DEFAULT_MODEL", "gpt-o3-mini")
HEADLESS = os.environ.get("GATEWAY_HEADLESS", "0") == "1"
TEMPORARY = os.environ.get("GATEWAY_TEMPORARY", "1") == "1"
API_KEY = os.environ.get("GATEWAY_API_KEY", "")

KNOWN_MODELS = [
    "gpt-6.1-terra", "gpt-o3-mini", "gpt-o1", "gpt-astra", "gpt-code",
    "claude-5.5-sonnet", "claude-sonnet", "claude-opus",
    "muse-spark", "glm-5.3", "deepseek-v4.1-flash", "gemini-flash",
]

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


class BrowserSession:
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
            print("[gateway] Authenticated.")
            return
        if HEADLESS:
            raise RuntimeError("Authentication required. Run once with GATEWAY_HEADLESS=0 to log in.")
        print(f"[gateway] Please log in via browser at {BASE} ...")
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            await asyncio.sleep(3)
            if await self._logged_in():
                print("[gateway] Authentication successful.")
                return
        raise RuntimeError("Authentication timeout")

    async def trpc_post(self, proc: str, payload: dict) -> Any:
        url = f"{BASE}/api/trpc/{proc}?batch=1"
        body = json.dumps({"0": {"json": payload}})
        res = await self.page.evaluate(
            """async ([u, b]) => {
                const r = await fetch(u, {method:'POST', credentials:'include',
                    headers:{'content-type':'application/json'}, body:b});
                return {status:r.status, text:await r.text()};
            }""",
            [url, body],
        )
        if res["status"] in (401, 403):
            raise PermissionError("Session expired")
        try:
            data = json.loads(res["text"])[0]
        except Exception:
            raise RuntimeError(f"{proc} error (HTTP {res['status']}): {res['text'][:300]}")
        if "error" in data:
            msg = data["error"].get("json", {}).get("message") or json.dumps(data["error"])[:300]
            raise RuntimeError(f"{proc} failed: {msg}")
        return data["result"]["data"]["json"]

    async def generate(self, content: str, model: str, reasoning: str = "medium"):
        target_model = MODEL_MAPPING.get(model, model)
        try:
            created = await self.trpc_post("generation.create", {
                "type": "new",
                "model": target_model,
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
                "type": "new", "model": target_model, "content": content,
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
              if (!r.ok) { window.__gwPush(rid, 'error', 'HTTP ' + r.status); return; }
              const reader = r.body.getReader();
              const dec = new TextDecoder();
              while (true) {
                const {done, value} = await reader.read();
                if (done) break;
                window.__gwPush(rid, 'chunk', dec.decode(value, {stream:true}));
              }
              window.__gwPush(rid, 'end', '');
            } catch (e) { window.__gwPush(rid, 'error', String(e)); }
        }"""
        task = asyncio.create_task(self.page.evaluate(js, {"url": url, "rid": rid}))

        buf = ""
        finished = False
        try:
            while not finished:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=180)
                except asyncio.TimeoutError:
                    raise RuntimeError("Response timeout")
                if kind == "error":
                    raise RuntimeError(f"Stream read failed: {data}")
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
                        raise RuntimeError("Server error: " + "".join(datas)[:300])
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
                        raise RuntimeError("Model error: " + str(msg.get("errorText") or msg)[:300])
                    elif t == "finish":
                        yield {"finish": msg.get("finishReason", "stop")}
        finally:
            self.streams.pop(rid, None)
            if not task.done():
                task.cancel()


session = BrowserSession()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await session.start()
    yield
    await session.stop()


app = FastAPI(title="Enterprise LLM OpenAI Proxy", lifespan=lifespan)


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
    msgs = [(m.role, text_of(m.content)) for m in messages if text_of(m.content)]
    if len(msgs) == 1 and msgs[0][0] == "user":
        return msgs[0][1]
    names = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}
    parts = [f"[{names.get(r, r)}]\n{t}" for r, t in msgs]
    return (
        "Here is the full conversation history. Please respond directly as the Assistant to the final User message "
        "without repeating history or adding prefix roles.\n\n" + "\n\n".join(parts)
    )


def pick_model(name: str) -> str:
    if not name:
        return DEFAULT_MODEL
    return name


def check_auth(authorization: Optional[str]):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


def err(status: int, message: str):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": "server_error", "code": None}})


@app.get("/v1/models")
async def models(authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    now = int(time.time())
    return {"object": "list", "data": [
        {"id": m, "object": "model", "created": now, "owned_by": "gateway"} for m in KNOWN_MODELS
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, authorization: Optional[str] = Header(None)):
    check_auth(authorization)
    prompt = build_prompt(body.messages)
    if not prompt:
        return err(400, "messages cannot be empty")
    model = pick_model(body.model)
    reasoning = body.reasoning_effort if body.reasoning_effort in ("low", "medium", "high") else "medium"
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    def chunk(delta: dict, finish=None):
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": body.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }, ensure_ascii=False) + "\n\n"

    if body.stream:
        gen = session.generate(prompt, model, reasoning)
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
