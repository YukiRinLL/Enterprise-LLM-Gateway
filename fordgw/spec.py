"""与协议无关的内部请求/结果结构。各协议适配层把请求转成 ChatSpec，引擎只认 ChatSpec。"""
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def new_id(prefix: str, n: int = 24) -> str:
    return prefix + uuid.uuid4().hex[:n]


@dataclass
class ToolDef:
    name: str
    description: str = ""
    parameters: Dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON 字符串


@dataclass
class FileInput:
    name: str
    data: bytes
    mime: str = "application/octet-stream"


@dataclass
class Msg:
    role: str  # system | user | assistant | tool
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


@dataclass
class ChatSpec:
    model: str                      # 客户端传入的模型名（原样回显）
    site_model: str                 # 站点内部模型 ID
    messages: List[Msg]
    files: List[FileInput] = field(default_factory=list)   # 待上传的图片/文件
    tools: List[ToolDef] = field(default_factory=list)
    tool_choice: str = "auto"       # auto | none | required | function
    tool_choice_name: Optional[str] = None
    parallel_tool_calls: bool = True
    stop: List[str] = field(default_factory=list)
    max_tokens: Optional[int] = None
    json_mode: Optional[Dict[str, Any]] = None   # {"type": "json_object"|"json_schema", "schema": {...}}
    reasoning: str = "medium"
    search: bool = False
    n: int = 1
    ignored: List[str] = field(default_factory=list)   # 收到但无法转发的参数，仅用于日志


@dataclass
class Result:
    text: str = ""
    reasoning: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish: str = "stop"            # stop | length | tool_calls
    stop_sequence: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0


_CJK = re.compile(r"[\u2e80-\u9fff\uac00-\ud7af\uff00-\uffef]")


def char_weight(ch: str) -> float:
    """粗略估算：CJK 字符约 1 token，其余约 4 字符 1 token。"""
    return 1.0 if _CJK.match(ch) else 0.25


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(sum(char_weight(c) for c in text)))


def normalize_effort(v: Optional[str]) -> str:
    v = (v or "").lower()
    if v in ("low", "minimal", "none"):
        return "low"
    if v in ("high", "xhigh"):
        return "high"
    return "medium"
