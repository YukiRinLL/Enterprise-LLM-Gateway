"""OpenAI /v1/chat/completions 适配。"""
import asyncio
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from .common import (apply_headers, content_to_text, note_ignored, opt_int, resolve_model, stop_list)
from .config import Config
from .errors import GatewayError, InvalidRequest, openai_error_body
from .logs import logger
from .spec import ChatSpec, Msg, Result, ToolCall, ToolDef, new_id, normalize_effort

# 收到但上游无法实现的参数（仅记录日志，不报错，保证客户端兼容）
IGNORED = ["temperature", "top_p", "frequency_penalty", "presence_penalty", "logit_bias", "logprobs",
           "top_logprobs", "seed", "service_tier", "store", "metadata", "prediction", "audio",
           "modalities", "web_search_options", "user", "safety_identifier", "prompt_cache_key"]


def parse_tools(body: Dict[str, Any]) -> List[ToolDef]:
    tools: List[ToolDef] = []
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" else None
        if fn is None and t.get("type") in (None, "function") and "name" in t:   # Responses 风格
            fn = t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue                                                         # 内置工具(web_search 等)忽略
        tools.append(ToolDef(fn["name"], fn.get("description", "") or "",
                             fn.get("parameters") or {"type": "object", "properties": {}}))
    for f in body.get("functions") or []:                                    # 旧版 functions
        if isinstance(f, dict) and f.get("name"):
            tools.append(ToolDef(f["name"], f.get("description", "") or "",
                                 f.get("parameters") or {"type": "object", "properties": {}}))
    return tools


def parse_tool_choice(v: Any, spec: ChatSpec) -> None:
    if v is None:
        return
    if isinstance(v, str):
        if v in ("none", "auto", "required"):
            spec.tool_choice = v
        elif v == "any":
            spec.tool_choice = "required"
        return
    if isinstance(v, dict):
        name = (v.get("function") or {}).get("name") or v.get("name")
        if name:
            if v.get("type") in (None, "function", "tool"):
                spec.tool_choice, spec.tool_choice_name = "function", name
        elif v.get("type") == "any":
            spec.tool_choice = "required"
        elif v.get("type") in ("none", "auto"):
            spec.tool_choice = v["type"]


def parse_response_format(rf: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(rf, dict):
        return None
    t = rf.get("type")
    if t == "json_object":
        return {"type": "json_object"}
    if t == "json_schema":
        js = rf.get("json_schema") or {}
        return {"type": "json_schema", "schema": js.get("schema")}
    return None


def _effort(body: Dict[str, Any]) -> Optional[str]:
    r = body.get("reasoning")
    if isinstance(r, dict) and r.get("effort"):
        return r["effort"]
    return body.get("reasoning_effort")


async def build_spec(cfg: Config, body: Dict[str, Any], request) -> ChatSpec:
    msgs_in = body.get("messages")
    if not isinstance(msgs_in, list) or not msgs_in:
        raise InvalidRequest("messages 不能为空", param="messages")
    shown, site, search = resolve_model(cfg, body.get("model"))
    msgs: List[Msg] = []
    files: list = []
    for i, m in enumerate(msgs_in):
        if not isinstance(m, dict) or "role" not in m:
            raise InvalidRequest(f"messages[{i}] 缺少 role", param="messages")
        role = m["role"]
        if role in ("developer",):
            role = "system"
        if role == "function":                                   # 旧版 function 角色
            txt = await content_to_text(cfg, m.get("content"), files)
            msgs.append(Msg("tool", txt, tool_call_id=m.get("name"), name=m.get("name")))
            continue
        tcs: List[ToolCall] = []
        for tc in m.get("tool_calls") or []:
            fn = (tc or {}).get("function") or {}
            if fn.get("name"):
                a = fn.get("arguments", "{}")
                tcs.append(ToolCall(tc.get("id") or new_id("call_"), fn["name"],
                                    a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)))
        if isinstance(m.get("function_call"), dict) and m["function_call"].get("name"):
            fc = m["function_call"]
            tcs.append(ToolCall(new_id("call_"), fc["name"], fc.get("arguments") or "{}"))
        msgs.append(Msg(role, await content_to_text(cfg, m.get("content"), files), tcs,
                        tool_call_id=m.get("tool_call_id"), name=m.get("name")))

    spec = ChatSpec(
        model=shown, site_model=site, messages=msgs, files=files, tools=parse_tools(body),
        stop=stop_list(body.get("stop")),
        max_tokens=opt_int(body, "max_completion_tokens", "max_tokens"),
        json_mode=parse_response_format(body.get("response_format")),
        reasoning=normalize_effort(_effort(body)),
        search=search or bool(body.get("web_search_options")),
        parallel_tool_calls=body.get("parallel_tool_calls") is not False,
        n=1,
    )
    choice = body.get("tool_choice")
    if choice is None and body.get("function_call") is not None:
        fc = body["function_call"]                     # 旧版: "auto"|"none"|{"name": ...}
        choice = fc if isinstance(fc, str) else {"type": "function", "function": {"name": fc.get("name")}}
    parse_tool_choice(choice, spec)
    n = body.get("n", 1)
    if n is not None:
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 8:
            raise InvalidRequest("`n` 必须是 1~8 的整数", param="n")
        spec.n = n
    spec.ignored = note_ignored(body, IGNORED)
    apply_headers(spec, request)
    return spec


# --------------------------------------------------------------------------- #
def usage_dict(res: Result, include_details: bool = True) -> Dict[str, Any]:
    u: Dict[str, Any] = {
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "total_tokens": res.prompt_tokens + res.completion_tokens,
    }
    if include_details:
        u["prompt_tokens_details"] = {"cached_tokens": 0, "audio_tokens": 0}
        u["completion_tokens_details"] = {"reasoning_tokens": res.reasoning_tokens, "audio_tokens": 0,
                                          "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}
    return u


def tool_calls_json(tcs: List[ToolCall], with_index: bool = False) -> List[Dict[str, Any]]:
    out = []
    for i, tc in enumerate(tcs):
        d: Dict[str, Any] = {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments}}
        if with_index:
            d["index"] = i
        out.append(d)
    return out


def finish_reason(res: Result, legacy_functions: bool) -> str:
    if res.finish == "tool_calls" and legacy_functions:
        return "function_call"
    return res.finish


def message_json(res: Result, spec: ChatSpec, legacy: bool, expose_reasoning: bool) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": res.text or (None if res.tool_calls else "")}
    if res.tool_calls:
        if legacy:
            msg["function_call"] = {"name": res.tool_calls[0].name, "arguments": res.tool_calls[0].arguments}
        else:
            msg["tool_calls"] = tool_calls_json(res.tool_calls)
    if expose_reasoning and res.reasoning:
        msg["reasoning_content"] = res.reasoning
    msg["refusal"] = None
    msg["annotations"] = []
    return msg


async def complete(engine, cfg: Config, spec: ChatSpec, body: Dict[str, Any]) -> Dict[str, Any]:
    legacy = bool(body.get("functions")) and not body.get("tools")
    results = await asyncio.gather(*[engine.run(spec) for _ in range(spec.n)])
    choices = []
    for i, r in enumerate(results):
        choices.append({"index": i, "message": message_json(r, spec, legacy, cfg.expose_reasoning),
                        "finish_reason": finish_reason(r, legacy), "logprobs": None})
    total = Result(prompt_tokens=results[0].prompt_tokens * len(results),
                   completion_tokens=sum(r.completion_tokens for r in results),
                   reasoning_tokens=sum(r.reasoning_tokens for r in results))
    return {"id": new_id("chatcmpl-"), "object": "chat.completion", "created": int(time.time()),
            "model": spec.model, "choices": choices, "usage": usage_dict(total),
            "service_tier": "default", "system_fingerprint": None}


def _sse(obj: Any) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


async def sse_response(engine, cfg: Config, spec: ChatSpec, body: Dict[str, Any]):
    """返回 (异步生成器, 首事件已就绪)。首个事件前的异常会直接抛出，由路由转成 HTTP 错误。"""
    legacy = bool(body.get("functions")) and not body.get("tools")
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    cid, created = new_id("chatcmpl-"), int(time.time())
    agen = engine.stream(spec)

    def chunk(delta: Dict[str, Any], finish: Optional[str] = None, usage: Any = "omit") -> str:
        o: Dict[str, Any] = {"id": cid, "object": "chat.completion.chunk", "created": created,
                             "model": spec.model, "system_fingerprint": None,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}]}
        if include_usage:
            o["usage"] = None
        return _sse(o)

    first = await agen.__anext__()          # 这里的异常会向上抛

    async def body_gen() -> AsyncIterator[str]:
        yield chunk({"role": "assistant", "content": "", "refusal": None})
        ev: Optional[tuple] = first
        n_calls = 0
        done: Optional[Result] = None
        try:
            while ev is not None:
                kind, data = ev
                if kind == "text":
                    yield chunk({"content": data})
                elif kind == "reasoning":
                    yield chunk({"reasoning_content": data})
                elif kind == "tool_call":
                    tc: ToolCall = data
                    if legacy:
                        yield chunk({"function_call": {"name": tc.name, "arguments": tc.arguments}})
                    else:
                        yield chunk({"tool_calls": [{"index": n_calls, "id": tc.id, "type": "function",
                                                     "function": {"name": tc.name, "arguments": tc.arguments}}]})
                    n_calls += 1
                elif kind == "done":
                    done = data
                try:
                    ev = await agen.__anext__()
                except StopAsyncIteration:
                    ev = None
            fin = finish_reason(done, legacy) if done else "stop"
            yield chunk({}, fin)
            if include_usage and done:
                yield _sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": spec.model,
                            "choices": [], "usage": usage_dict(done)})
        except GatewayError as e:
            yield _sse(openai_error_body(e))
        except Exception as e:                       # noqa: BLE001
            logger.exception("流式输出异常")
            yield _sse({"error": {"message": str(e), "type": "server_error", "code": None}})
        finally:
            await agen.aclose()
        yield "data: [DONE]\n\n"

    return body_gen()
