"""OpenAI Responses API (/v1/responses) 适配。

previous_response_id 通过进程内存中的 LRU 存储实现（重启后失效）。
"""
import json
import time
from collections import OrderedDict
from typing import Any, AsyncIterator, Dict, List, Optional

from .common import apply_headers, content_to_text, note_ignored, opt_int, resolve_model, stop_list
from .config import Config
from .errors import GatewayError, InvalidRequest, openai_error_body
from .logs import logger
from .openai_chat import parse_tool_choice, parse_tools
from .spec import ChatSpec, Msg, Result, ToolCall, new_id, normalize_effort

IGNORED = ["temperature", "top_p", "truncation", "metadata", "user", "store", "service_tier",
           "include", "background", "prompt", "top_logprobs", "safety_identifier", "prompt_cache_key"]


class ResponseStore:
    def __init__(self, size: int):
        self.size = size
        self.d: "OrderedDict[str, List[Msg]]" = OrderedDict()

    def put(self, rid: str, msgs: List[Msg]):
        self.d[rid] = msgs
        while len(self.d) > self.size:
            self.d.popitem(last=False)

    def get(self, rid: str) -> Optional[List[Msg]]:
        v = self.d.get(rid)
        if v is not None:
            self.d.move_to_end(rid)
        return v


async def _items_to_msgs(cfg: Config, inp: Any, files: list) -> List[Msg]:
    if isinstance(inp, str):
        return [Msg("user", inp)]
    if not isinstance(inp, list):
        raise InvalidRequest("`input` 必须是字符串或数组", param="input")
    msgs: List[Msg] = []
    for it in inp:
        if isinstance(it, str):
            msgs.append(Msg("user", it))
            continue
        if not isinstance(it, dict):
            continue
        t = it.get("type") or ("message" if "role" in it else None)
        if t == "message":
            role = "system" if it.get("role") == "developer" else it.get("role", "user")
            msgs.append(Msg(role, await content_to_text(cfg, it.get("content"), files)))
        elif t == "function_call":
            tc = ToolCall(it.get("call_id") or it.get("id") or new_id("call_"), it.get("name", ""),
                          it.get("arguments") or "{}")
            if msgs and msgs[-1].role == "assistant":
                msgs[-1].tool_calls.append(tc)
            else:
                msgs.append(Msg("assistant", "", [tc]))
        elif t == "function_call_output":
            out = it.get("output")
            msgs.append(Msg("tool", out if isinstance(out, str) else json.dumps(out, ensure_ascii=False),
                            tool_call_id=it.get("call_id")))
        # reasoning / item_reference 等忽略
    return msgs


async def build_spec(cfg: Config, store: ResponseStore, body: Dict[str, Any], request) -> ChatSpec:
    shown, site, search = resolve_model(cfg, body.get("model"))
    msgs: List[Msg] = []
    files: list = []
    prev = body.get("previous_response_id")
    if prev:
        hist = store.get(prev)
        if hist is None:
            raise InvalidRequest(f"找不到 previous_response_id={prev}（网关重启或已被淘汰）",
                                 param="previous_response_id", code="response_not_found", status=404)
        msgs.extend(hist)
    if body.get("instructions"):
        msgs.insert(0, Msg("system", str(body["instructions"])))
    if "input" not in body:
        raise InvalidRequest("缺少 `input`", param="input")
    msgs.extend(await _items_to_msgs(cfg, body["input"], files))

    jm = None
    fmt = (body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None
    if isinstance(fmt, dict):
        if fmt.get("type") == "json_object":
            jm = {"type": "json_object"}
        elif fmt.get("type") == "json_schema":
            jm = {"type": "json_schema", "schema": fmt.get("schema")}
    effort = (body.get("reasoning") or {}).get("effort") if isinstance(body.get("reasoning"), dict) else None
    spec = ChatSpec(
        model=shown, site_model=site, messages=msgs, files=files, tools=parse_tools(body),
        max_tokens=opt_int(body, "max_output_tokens"), json_mode=jm,
        reasoning=normalize_effort(effort), search=search or any(
            isinstance(t, dict) and str(t.get("type", "")).startswith("web_search") for t in body.get("tools") or []),
        parallel_tool_calls=body.get("parallel_tool_calls") is not False)
    parse_tool_choice(body.get("tool_choice"), spec)
    spec.ignored = note_ignored(body, IGNORED)
    apply_headers(spec, request)
    return spec


# --------------------------------------------------------------------------- #
def _usage(res: Result) -> Dict[str, Any]:
    return {"input_tokens": res.prompt_tokens, "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": res.completion_tokens,
            "output_tokens_details": {"reasoning_tokens": res.reasoning_tokens},
            "total_tokens": res.prompt_tokens + res.completion_tokens}


def _output_items(res: Result) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if res.text or not res.tool_calls:
        items.append({"id": new_id("msg_"), "type": "message", "status": "completed", "role": "assistant",
                      "content": [{"type": "output_text", "text": res.text, "annotations": []}]})
    for tc in res.tool_calls:
        items.append({"id": new_id("fc_"), "type": "function_call", "status": "completed",
                      "call_id": tc.id, "name": tc.name, "arguments": tc.arguments})
    return items


def _envelope(rid: str, created: int, spec: ChatSpec, body: Dict[str, Any], status: str,
              output: List[Dict[str, Any]], usage: Any) -> Dict[str, Any]:
    return {"id": rid, "object": "response", "created_at": created, "status": status, "error": None,
            "incomplete_details": None, "instructions": body.get("instructions"),
            "max_output_tokens": body.get("max_output_tokens"), "model": spec.model, "output": output,
            "parallel_tool_calls": spec.parallel_tool_calls, "previous_response_id": body.get("previous_response_id"),
            "reasoning": {"effort": spec.reasoning, "summary": None}, "store": True, "temperature": 1.0,
            "text": body.get("text") or {"format": {"type": "text"}}, "tool_choice": body.get("tool_choice", "auto"),
            "tools": body.get("tools") or [], "top_p": 1.0, "truncation": "disabled", "usage": usage,
            "user": body.get("user"), "metadata": body.get("metadata") or {}}


def _remember(store: ResponseStore, rid: str, spec: ChatSpec, res: Result):
    store.put(rid, spec.messages + [Msg("assistant", res.text, list(res.tool_calls))])


async def complete(engine, store: ResponseStore, spec: ChatSpec, body: Dict[str, Any]) -> Dict[str, Any]:
    res = await engine.run(spec)
    rid, created = new_id("resp_"), int(time.time())
    _remember(store, rid, spec, res)
    out = _envelope(rid, created, spec, body, "incomplete" if res.finish == "length" else "completed",
                    _output_items(res), _usage(res))
    if res.finish == "length":
        out["incomplete_details"] = {"reason": "max_output_tokens"}
    return out


def _ev(name: str, data: Dict[str, Any], seq: List[int]) -> str:
    data = {"type": name, "sequence_number": seq[0], **data}
    seq[0] += 1
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def sse_response(engine, store: ResponseStore, spec: ChatSpec, body: Dict[str, Any]):
    rid, created = new_id("resp_"), int(time.time())
    agen = engine.stream(spec)
    first = await agen.__anext__()
    seq = [0]

    async def gen() -> AsyncIterator[str]:
        base = _envelope(rid, created, spec, body, "in_progress", [], None)
        yield _ev("response.created", {"response": base}, seq)
        yield _ev("response.in_progress", {"response": base}, seq)
        ev: Optional[tuple] = first
        out_idx = 0
        msg_id: Optional[str] = None
        text_acc = ""
        items: List[Dict[str, Any]] = []
        done: Optional[Result] = None

        def close_msg():
            nonlocal msg_id, out_idx
            evs: List[str] = []
            if msg_id is None:
                return evs
            part = {"type": "output_text", "text": text_acc, "annotations": []}
            evs.append(_ev("response.output_text.done", {"item_id": msg_id, "output_index": out_idx,
                                                         "content_index": 0, "text": text_acc}, seq))
            evs.append(_ev("response.content_part.done", {"item_id": msg_id, "output_index": out_idx,
                                                          "content_index": 0, "part": part}, seq))
            item = {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [part]}
            items.append(item)
            evs.append(_ev("response.output_item.done", {"output_index": out_idx, "item": item}, seq))
            msg_id = None
            out_idx += 1
            return evs
        try:
            while ev is not None:
                kind, data = ev
                if kind == "text":
                    if msg_id is None:
                        msg_id, text_acc = new_id("msg_"), ""
                        yield _ev("response.output_item.added", {"output_index": out_idx, "item": {
                            "id": msg_id, "type": "message", "status": "in_progress", "role": "assistant",
                            "content": []}}, seq)
                        yield _ev("response.content_part.added", {"item_id": msg_id, "output_index": out_idx,
                                                                  "content_index": 0, "part": {
                                                                      "type": "output_text", "text": "",
                                                                      "annotations": []}}, seq)
                    text_acc += data
                    yield _ev("response.output_text.delta", {"item_id": msg_id, "output_index": out_idx,
                                                             "content_index": 0, "delta": data}, seq)
                elif kind == "tool_call":
                    for s in close_msg():
                        yield s
                    tc: ToolCall = data
                    fid = new_id("fc_")
                    base_item = {"id": fid, "type": "function_call", "call_id": tc.id, "name": tc.name}
                    yield _ev("response.output_item.added", {"output_index": out_idx, "item": {
                        **base_item, "status": "in_progress", "arguments": ""}}, seq)
                    yield _ev("response.function_call_arguments.delta", {
                        "item_id": fid, "output_index": out_idx, "delta": tc.arguments}, seq)
                    yield _ev("response.function_call_arguments.done", {
                        "item_id": fid, "output_index": out_idx, "arguments": tc.arguments}, seq)
                    item = {**base_item, "status": "completed", "arguments": tc.arguments}
                    items.append(item)
                    yield _ev("response.output_item.done", {"output_index": out_idx, "item": item}, seq)
                    out_idx += 1
                elif kind == "done":
                    done = data
                try:
                    ev = await agen.__anext__()
                except StopAsyncIteration:
                    ev = None
            for s in close_msg():
                yield s
            if done is None:
                done = Result()
            _remember(store, rid, spec, done)
            final = _envelope(rid, created, spec, body, "incomplete" if done.finish == "length" else "completed",
                              items, _usage(done))
            yield _ev("response.incomplete" if done.finish == "length" else "response.completed",
                      {"response": final}, seq)
        except GatewayError as e:
            err = openai_error_body(e)["error"]
            yield _ev("error", {"code": err["code"], "message": err["message"], "param": err["param"]}, seq)
            yield _ev("response.failed", {"response": {**base, "status": "failed", "error": {
                "code": err["code"] or "server_error", "message": err["message"]}}}, seq)
        except Exception as e:  # noqa: BLE001
            logger.exception("流式输出异常")
            yield _ev("error", {"code": "server_error", "message": str(e), "param": None}, seq)
        finally:
            await agen.aclose()

    return gen()
