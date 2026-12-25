"""各协议适配层共用的工具函数。"""
import hmac
import json
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Request

from .config import Config
from .errors import AuthFailed, InvalidRequest, ModelNotFound
from .logs import clip, logger
from .spec import ChatSpec, normalize_effort


# --------------------------------------------------------------------------- #
# 鉴权 / 请求读取
# --------------------------------------------------------------------------- #
def check_auth(request: Request) -> None:
    keys: List[str] = request.app.state.cfg.api_keys
    if not keys:
        return
    h = request.headers
    given = h.get("x-api-key") or ""
    auth = h.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        given = given or auth[7:].strip()
    if not any(hmac.compare_digest(given.encode(), k.encode()) for k in keys):
        raise AuthFailed("Invalid API key")


async def read_json(request: Request) -> Dict[str, Any]:
    raw = await request.body()
    try:
        body = json.loads(raw or b"{}")
    except Exception:
        raise InvalidRequest("请求体不是合法的 JSON")
    if not isinstance(body, dict):
        raise InvalidRequest("请求体必须是 JSON 对象")
    logger.info("收到 %s %s 原始请求: %s", request.method, request.url.path,
                clip(json.dumps(body, ensure_ascii=False)))
    return body


# --------------------------------------------------------------------------- #
# 模型 / 推理 / 搜索
# --------------------------------------------------------------------------- #
def resolve_model(cfg: Config, name: Optional[str]) -> Tuple[str, str, bool]:
    """返回 (回显给客户端的模型名, 站点内部模型 ID, 是否联网搜索)。

    支持 "model:online" 后缀（OpenRouter 习惯）开启联网搜索。
    """
    search = False
    shown = name or cfg.default_model
    base = shown
    if isinstance(base, str) and base.endswith(":online"):
        base, search = base[: -len(":online")], True
    site = cfg.lookup_model(base)
    if site is None:
        if cfg.strict_models and name:
            raise ModelNotFound(f"The model `{name}` does not exist", param="model")
        site = cfg.default_site_model()
        if name:
            logger.warning("未知模型 %r，回退到默认模型 %s", name, site)
    return shown, site, search


def header_flags(request: Request) -> Tuple[bool, Optional[str]]:
    """X-Ford-Search / X-Ford-Reasoning 请求头。"""
    h = request.headers
    search = (h.get("x-ford-search") or "").lower() in ("1", "true", "yes", "on")
    return search, h.get("x-ford-reasoning")


def apply_headers(spec: ChatSpec, request: Request) -> None:
    search, reasoning = header_flags(request)
    if search:
        spec.search = True
    if reasoning:
        spec.reasoning = normalize_effort(reasoning)


# --------------------------------------------------------------------------- #
# 内容片段
# --------------------------------------------------------------------------- #
_UNSUPPORTED_PARTS = {
    "image_url", "input_image", "image", "input_audio", "audio", "file", "input_file", "document", "video",
}


def unsupported_part(cfg: Config, kind: str) -> str:
    if cfg.image_policy == "placeholder":
        return f"[{kind} omitted: not supported by the upstream]"
    raise InvalidRequest(
        f"当前上游不支持 `{kind}` 类型的输入。设置环境变量 FORD_LLM_IMAGE_POLICY=placeholder 可改为忽略并用占位文本替代。",
        param="messages", code="unsupported_content")


def parts_to_text(cfg: Config, content: Any) -> str:
    """OpenAI/Responses 风格的 content（字符串或片段数组）-> 文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    out: List[str] = []
    for p in content or []:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            t = p.get("type")
            if t in (None, "text", "input_text", "output_text"):
                out.append(str(p.get("text", "")))
            elif t == "refusal":
                out.append(str(p.get("refusal", "")))
            elif t in _UNSUPPORTED_PARTS:
                out.append(unsupported_part(cfg, t))
            # 其它未知类型静默忽略
    return "".join(out)


def stop_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, list):
        return [str(s) for s in v if isinstance(s, str) and s]
    return []


def opt_int(body: Dict[str, Any], *names: str) -> Optional[int]:
    for n in names:
        v = body.get(n)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise InvalidRequest(f"`{n}` 必须是非负整数", param=n)
        return int(v)
    return None


def note_ignored(body: Dict[str, Any], names: List[str]) -> List[str]:
    return [n for n in names if body.get(n) not in (None, [], {})]
