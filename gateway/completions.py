"""旧版 /v1/completions 适配（prompt -> 单条 user 消息）。"""
import asyncio
import json
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from .common import apply_headers, note_ignored, opt_int, resolve_model, stop_list
from .config import Config
from .errors import GatewayError, InvalidRequest, openai_error_body
from .logs import logger
from .spec import ChatSpec, Msg, Result, new_id, normalize_effort

IGNORED = ["temperature", "top_p", "frequency_penalty", "presence_penalty", "logit_bias", "logprobs",
           "seed", "suffix", "best_of", "user"]


def _prompts(body: Dict[str, Any]) -> List[str]:
    p = body.get("prompt")
    if isinstance(p, str):
        return [p]
    if isinstance(p, list) and p and all(isinstance(x, str) for x in p):
        return p
    raise InvalidRequest("`prompt` 必须是字符串或字符串数组（暂不支持 token 数组）", param="prompt")


def build_specs(cfg: Config, body: Dict[str, Any], request) -> List[ChatSpec]:
    shown, site, search = resolve_model(cfg, body.get("model"))
    n = body.get("n", 1) or 1
    if not isinstance(n, int) or not 1 <= n <= 8:
        raise InvalidRequest("`n` 必须是 1~8 的整数", param="n")
    specs = []
    for p in _prompts(body):
        spec = ChatSpec(model=shown, site_model=site, messages=[Msg("user", p)],
                        stop=stop_list(body.get("stop")), max_tokens=opt_int(body, "max_tokens"),
                        reasoning=normalize_effort(body.get("reasoning_effort")), search=search)
        spec.ignored = note_ignored(body, IGNORED)
        apply_headers(spec, request)
        specs.extend([spec] * n)
    return specs


async def complete(engine, specs: List[ChatSpec], body: Dict[str, Any]) -> Dict[str, Any]:
    results = await asyncio.gather(*[engine.run(s) for s in specs])
    echo = bool(body.get("echo"))
    prompts = _prompts(body)
    n = len(specs) // len(prompts)
    choices = []
    for i, r in enumerate(results):
        text = (prompts[i // n] if echo else "") + r.text
        choices.append({"text": text, "index": i, "logprobs": None,
                        "finish_reason": "length" if r.finish == "length" else "stop"})
    pt = sum(r.prompt_tokens for r in results)
    ct = sum(r.completion_tokens for r in results)
    return {"id": new_id("cmpl-"), "object": "text_completion", "created": int(time.time()),
            "model": specs[0].model, "choices": choices,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}}


def _sse(o: Any) -> str:
    return "data: " + json.dumps(o, ensure_ascii=False) + "\n\n"


async def sse_response(engine, specs: List[ChatSpec], body: Dict[str, Any]):
    if len(specs) != 1:
        raise InvalidRequest("流式输出暂不支持多个 prompt 或 n>1", param="stream")
    spec = specs[0]
    cid, created = new_id("cmpl-"), int(time.time())
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    agen = engine.stream(spec)
    first = await agen.__anext__()

    def chunk(text: str, finish: Optional[str] = None) -> str:
        o = {"id": cid, "object": "text_completion", "created": created, "model": spec.model,
             "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}]}
        if include_usage:
            o["usage"] = None
        return _sse(o)

    async def gen() -> AsyncIterator[str]:
        ev: Optional[tuple] = first
        done: Optional[Result] = None
        try:
            if body.get("echo"):
                yield chunk(_prompts(body)[0])
            while ev is not None:
                kind, data = ev
                if kind == "text":
                    yield chunk(data)
                elif kind == "done":
                    done = data
                try:
                    ev = await agen.__anext__()
                except StopAsyncIteration:
                    ev = None
            yield chunk("", "length" if done and done.finish == "length" else "stop")
            if include_usage and done:
                yield _sse({"id": cid, "object": "text_completion", "created": created, "model": spec.model,
                            "choices": [], "usage": {"prompt_tokens": done.prompt_tokens,
                                                     "completion_tokens": done.completion_tokens,
                                                     "total_tokens": done.prompt_tokens + done.completion_tokens}})
        except GatewayError as e:
            yield _sse(openai_error_body(e))
        except Exception as e:  # noqa: BLE001
            logger.exception("流式输出异常")
            yield _sse({"error": {"message": str(e), "type": "server_error", "code": None}})
        finally:
            await agen.aclose()
        yield "data: [DONE]\n\n"

    return gen()
