"""Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) 适配。"""
import json
from typing import Any, AsyncIterator, Dict, List, Optional

from .common import add_attachment, apply_headers, note_ignored, opt_int, resolve_model, stop_list
from .config import Config
from .errors import GatewayError, InvalidRequest, anthropic_error_body
from .logs import logger
from .prompt import build_prompt
from .spec import ChatSpec, Msg, Result, ToolCall, ToolDef, estimate_tokens, new_id, normalize_effort

IGNORED = ["temperature", "top_p", "top_k", "metadata", "service_tier", "container", "mcp_servers"]


async def _media_block(cfg: Config, files: list, b: Dict[str, Any], kind: str) -> str:
    """Anthropic 的 image/document 块（source 为 base64 或 url）-> 附件。"""
    src = b.get("source") or {}
    st = src.get("type")
    mime = src.get("media_type")
    if st == "base64":
        return await add_attachment(cfg, files, kind, data=src.get("data"), mime=mime,
                                    filename=b.get("title") if kind == "document" else None)
    if st == "url":
        return await add_attachment(cfg, files, kind, url=src.get("url"), mime=mime)
    return ""


async def _blocks_text(cfg: Config, content: Any, files: list) -> str:
    """Anthropic 的 text/图片/文档 块 -> 文本（并收集附件）。"""
    if isinstance(content, str):
        return content
    out: List[str] = []
    for b in content or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            out.append(str(b.get("text", "")))
        elif t == "image":
            out.append(await _media_block(cfg, files, b, "image"))
        elif t == "document":
            out.append(await _media_block(cfg, files, b, "document"))
    return "".join(out)


def _system_text(cfg: Config, system: Any) -> str:
    if isinstance(system, str):
        return system
    return "\n".join(str(b.get("text", "")) for b in system or [] if isinstance(b, dict) and b.get("type") == "text")


async def build_spec(cfg: Config, body: Dict[str, Any], request) -> ChatSpec:
    if not isinstance(body.get("messages"), list) or not body["messages"]:
        raise InvalidRequest("messages 不能为空", param="messages")
    if body.get("max_tokens") is None:
        raise InvalidRequest("max_tokens: Field required", param="max_tokens")
    shown, site, search = resolve_model(cfg, body.get("model"))
    msgs: List[Msg] = []
    files: list = []
    sys_text = _system_text(cfg, body.get("system"))
    if sys_text:
        msgs.append(Msg("system", sys_text))
    for m in body["messages"]:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant"):
            raise InvalidRequest(f"不支持的 role: {role}", param="messages")
        if isinstance(content, str):
            msgs.append(Msg(role, content))
            continue
        text_parts: List[str] = []
        calls: List[ToolCall] = []
        for b in content or []:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text":
                text_parts.append(str(b.get("text", "")))
            elif t == "image":
                text_parts.append(await _media_block(cfg, files, b, "image"))
            elif t == "document":
                text_parts.append(await _media_block(cfg, files, b, "document"))
            elif t == "tool_use":
                calls.append(ToolCall(b.get("id") or new_id("toolu_"), b.get("name", ""),
                                      json.dumps(b.get("input") or {}, ensure_ascii=False)))
            elif t == "tool_result":
                if text_parts:
                    msgs.append(Msg(role, "".join(text_parts)))
                    text_parts = []
                c = b.get("content")
                txt = c if isinstance(c, str) else await _blocks_text(cfg, c, files)
                if b.get("is_error"):
                    txt = "[error] " + txt
                msgs.append(Msg("tool", txt, tool_call_id=b.get("tool_use_id")))
            elif t == "thinking" or t == "redacted_thinking":
                continue
        if text_parts or calls:
            msgs.append(Msg(role, "".join(text_parts), calls))

    tools = [ToolDef(t["name"], t.get("description", "") or "", t.get("input_schema") or {"type": "object"})
             for t in body.get("tools") or [] if isinstance(t, dict) and t.get("name") and "input_schema" in t]
    spec = ChatSpec(model=shown, site_model=site, messages=msgs, files=files, tools=tools,
                    stop=stop_list(body.get("stop_sequences")), max_tokens=opt_int(body, "max_tokens"),
                    search=search or any(isinstance(t, dict) and str(t.get("type", "")).startswith("web_search")
                                         for t in body.get("tools") or []))
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        if tc.get("type") == "any":
            spec.tool_choice = "required"
        elif tc.get("type") == "tool" and tc.get("name"):
            spec.tool_choice, spec.tool_choice_name = "function", tc["name"]
        elif tc.get("type") == "none":
            spec.tool_choice = "none"
        if tc.get("disable_parallel_tool_use"):
            spec.parallel_tool_calls = False
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") == "enabled":
        budget = th.get("budget_tokens") or 0
        spec.reasoning = "high" if budget >= 16000 else "medium" if budget >= 4000 else "low"
    spec.ignored = note_ignored(body, IGNORED)
    apply_headers(spec, request)
    return spec


def _stop_reason(res: Result) -> str:
    if res.finish == "tool_calls":
        return "tool_use"
    if res.finish == "length":
        return "max_tokens"
    return "stop_sequence" if res.stop_sequence else "end_turn"


def _usage(res: Result) -> Dict[str, Any]:
    return {"input_tokens": res.prompt_tokens, "output_tokens": res.completion_tokens,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


def _content_blocks(res: Result, expose_reasoning: bool) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    if expose_reasoning and res.reasoning:
        blocks.append({"type": "thinking", "thinking": res.reasoning, "signature": ""})
    if res.text or not res.tool_calls:
        blocks.append({"type": "text", "text": res.text})
    for tc in res.tool_calls:
        try:
            inp = json.loads(tc.arguments or "{}")
        except Exception:
            inp = {"_raw": tc.arguments}
        blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": inp})
    return blocks


async def complete(engine, cfg: Config, spec: ChatSpec) -> Dict[str, Any]:
    res = await engine.run(spec)
    return {"id": new_id("msg_"), "type": "message", "role": "assistant", "model": spec.model,
            "content": _content_blocks(res, cfg.expose_reasoning), "stop_reason": _stop_reason(res),
            "stop_sequence": res.stop_sequence, "usage": _usage(res)}


def count_tokens(spec: ChatSpec) -> int:
    return estimate_tokens(build_prompt(spec))


def _ev(name: str, data: Dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data}, ensure_ascii=False)}\n\n"


async def sse_response(engine, cfg: Config, spec: ChatSpec):
    mid = new_id("msg_")
    agen = engine.stream(spec)
    first = await agen.__anext__()
    prompt_tokens = count_tokens(spec)

    async def gen() -> AsyncIterator[str]:
        yield _ev("message_start", {"message": {
            "id": mid, "type": "message", "role": "assistant", "model": spec.model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": prompt_tokens, "output_tokens": 1}}})
        idx = -1
        cur: Optional[str] = None      # 当前打开的块类型: text | thinking
        done: Optional[Result] = None
        ev: Optional[tuple] = first

        def close():
            nonlocal cur
            if cur is None:
                return []
            cur = None
            return [_ev("content_block_stop", {"index": idx})]

        def open_block(kind: str):
            nonlocal idx, cur
            out = close()
            idx += 1
            cur = kind
            block = {"type": "text", "text": ""} if kind == "text" else {"type": "thinking", "thinking": "", "signature": ""}
            out.append(_ev("content_block_start", {"index": idx, "content_block": block}))
            return out
        try:
            yield _ev("ping", {})
            while ev is not None:
                kind, data = ev
                if kind in ("text", "reasoning"):
                    want = "text" if kind == "text" else "thinking"
                    if cur != want:
                        for s in open_block(want):
                            yield s
                    delta = ({"type": "text_delta", "text": data} if kind == "text"
                             else {"type": "thinking_delta", "thinking": data})
                    yield _ev("content_block_delta", {"index": idx, "delta": delta})
                elif kind == "tool_call":
                    for s in close():
                        yield s
                    tc: ToolCall = data
                    idx += 1
                    yield _ev("content_block_start", {"index": idx, "content_block": {
                        "type": "tool_use", "id": tc.id, "name": tc.name, "input": {}}})
                    yield _ev("content_block_delta", {"index": idx, "delta": {
                        "type": "input_json_delta", "partial_json": tc.arguments}})
                    yield _ev("content_block_stop", {"index": idx})
                elif kind == "done":
                    done = data
                try:
                    ev = await agen.__anext__()
                except StopAsyncIteration:
                    ev = None
            for s in close():
                yield s
            if idx < 0:   # 没有任何内容也要给一个空文本块
                for s in open_block("text"):
                    yield s
                for s in close():
                    yield s
            done = done or Result()
            yield _ev("message_delta", {"delta": {"stop_reason": _stop_reason(done),
                                                  "stop_sequence": done.stop_sequence},
                                        "usage": {"output_tokens": done.completion_tokens}})
            yield _ev("message_stop", {})
        except GatewayError as e:
            yield f"event: error\ndata: {json.dumps(anthropic_error_body(e), ensure_ascii=False)}\n\n"
        except Exception as e:  # noqa: BLE001
            logger.exception("流式输出异常")
            yield ("event: error\ndata: " + json.dumps({"type": "error", "error": {
                "type": "api_error", "message": str(e)}}, ensure_ascii=False) + "\n\n")
        finally:
            await agen.aclose()

    return gen()
