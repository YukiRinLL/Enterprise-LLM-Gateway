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
    """X-Gateway-Search / X-Gateway-Reasoning 请求头。"""
    h = request.headers
    search = (h.get("x-gateway-search") or "").lower() in ("1", "true", "yes", "on")
    return search, h.get("x-gateway-reasoning")


def apply_headers(spec: ChatSpec, request: Request) -> None:
    search, reasoning = header_flags(request)
    if search:
        spec.search = True
    if reasoning:
        spec.reasoning = normalize_effort(reasoning)


# --------------------------------------------------------------------------- #
# 内容片段 / 附件
# --------------------------------------------------------------------------- #
_DEFAULTS = {
    "image": ("image.png", "image/png"),
    "document": ("document.pdf", "application/pdf"),
    "file": ("file.bin", "application/octet-stream"),
    "audio": ("audio.mp3", "audio/mpeg"),
}


def _unsupported(cfg: Config, kind: str, raise_error: bool = True) -> str:
    if cfg.image_policy == "placeholder":
        return f"[{kind} omitted: not supported by the upstream]"
    if raise_error:
        raise InvalidRequest(
            f"当前上游不支持 `{kind}` 类型的输入。设置 GATEWAY_IMAGE_POLICY=placeholder 可忽略，"
            "或保持默认 upload 以作为附件上传。", param="messages", code="unsupported_content")
    return ""


def mime_from_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    import mimetypes
    return mimetypes.guess_type(name)[0]


def _name_from_url(url: str) -> Optional[str]:
    from urllib.parse import unquote, urlparse
    base = unquote(os_path_basename(urlparse(url).path))
    return base or None


def os_path_basename(p: str) -> str:
    return p.replace("\\", "/").rsplit("/", 1)[-1]


def _decode_data_url(url: str) -> Tuple[bytes, Optional[str]]:
    import base64
    from urllib.parse import unquote_to_bytes
    header, _, payload = url.partition(",")
    mime = None
    if header.startswith("data:"):
        mime = header[5:].split(";")[0] or None
    data = base64.b64decode(payload) if ";base64" in header else unquote_to_bytes(payload)
    return data, mime


async def _download(url: str) -> Tuple[bytes, Optional[str]]:
    import httpx
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        r = await client.get(url)
    if r.status_code != 200:
        raise InvalidRequest(f"下载附件失败 {url[:80]} (HTTP {r.status_code})",
                             param="messages", code="attachment_download_failed")
    mime = (r.headers.get("content-type") or "").split(";")[0] or None
    return r.content, mime


async def add_attachment(cfg: Config, files: list, kind: str, *, data: Any = None,
                         url: Optional[str] = None, mime: Optional[str] = None,
                         filename: Optional[str] = None) -> str:
    """把一个附件加入 files 列表并返回写入提示词的占位说明。"""
    if cfg.image_policy == "error":
        return _unsupported(cfg, kind)
    if cfg.image_policy == "placeholder":
        return _unsupported(cfg, kind)

    name = filename
    data_mime = None
    if isinstance(data, str):
        if data.startswith("data:"):
            raw, data_mime = _decode_data_url(data)
        else:
            import base64
            try:
                raw = base64.b64decode(data)
            except Exception:
                raise InvalidRequest(f"无法解码 {kind} 的 base64 数据", param="messages", code="invalid_attachment")
    elif isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
    elif url:
        if url.startswith("data:"):
            raw, data_mime = _decode_data_url(url)
        else:
            if not name:
                name = _name_from_url(url)
            try:
                raw, data_mime = await _download(url)
            except InvalidRequest:
                raise
            except Exception as e:  # noqa: BLE001
                raise InvalidRequest(f"下载附件失败: {e}", param="messages", code="attachment_download_failed")
    else:
        return ""                                        # 例如仅有 file_id，暂不支持

    default_name, default_mime = _DEFAULTS.get(kind, _DEFAULTS["file"])
    if not name:
        name = default_name
    mime = mime or data_mime or mime_from_name(name) or default_mime
    limit = cfg.max_file_mb * 1024 * 1024
    if len(raw) > limit:
        raise InvalidRequest(f"附件 `{name}` 超过 {cfg.max_file_mb}MB 上限", param="messages", code="file_too_large")

    from .spec import FileInput
    files.append(FileInput(name=name, data=raw, mime=mime))
    return f"[attached {kind}: {name}]"


async def content_to_text(cfg: Config, content: Any, files: list) -> str:
    """OpenAI/Responses 风格的 content（字符串或片段数组）-> 文本，同时收集图片/文件附件。"""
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
            continue
        if not isinstance(p, dict):
            continue
        t = p.get("type")
        if t in (None, "text", "input_text", "output_text"):
            out.append(str(p.get("text", "")))
        elif t == "refusal":
            out.append(str(p.get("refusal", "")))
        elif t in ("image_url", "input_image", "image"):
            iu = p.get("image_url")
            url = iu.get("url") if isinstance(iu, dict) else iu
            if not url:
                url = p.get("url")
            out.append(await add_attachment(cfg, files, "image", url=url, filename=p.get("filename")))
        elif t in ("file", "input_file", "document"):
            src = p.get("file") if isinstance(p.get("file"), dict) else p
            fname = src.get("filename") or src.get("name")
            fdata = src.get("file_data") or src.get("data")
            furl = src.get("file_url") or src.get("url")
            if fdata is None and furl is None and src.get("file_id"):
                out.append(_unsupported(cfg, "file", raise_error=False))
                continue
            out.append(await add_attachment(cfg, files, "file", data=fdata, url=furl,
                                            mime=src.get("mime_type") or src.get("media_type"), filename=fname))
        elif t in ("input_audio", "audio", "video"):
            out.append(_unsupported(cfg, t, raise_error=False))
        # 其它未知类型静默忽略
    return "".join(out)


# 兼容旧调用（无附件收集需求时使用；遇到图片会按 policy 处理）
async def parts_to_text(cfg: Config, content: Any, files: Optional[list] = None) -> str:
    return await content_to_text(cfg, content, files if files is not None else [])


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
