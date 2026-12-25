"""把无状态的 messages/tools/response_format 压平成站点能接受的一条文本，并解析模型回复里的工具调用。

站点每次生成只接受一条用户消息，也没有原生 function calling，所以：
  * 工具定义以文本注入提示词，要求模型用 <tool_call>{...}</tool_call> 输出调用；
  * 回复里的 <tool_call> 块被解析成结构化 tool_calls。
"""
import json
import re
from typing import Any, Dict, List, Optional

from .spec import ChatSpec, Msg, ToolCall, ToolDef, new_id

TAG_OPEN = "<tool_call>"
TAG_CLOSE = "</tool_call>"

_NAMES = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}


# --------------------------------------------------------------------------- #
# 提示词构造
# --------------------------------------------------------------------------- #
def tools_block(tools: List[ToolDef], choice: str, choice_name: Optional[str], parallel: bool) -> str:
    defs = [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools]
    lines = [
        "# Tools",
        "You may call the following tools. Their definitions (JSON Schema parameters):",
        "<tools>",
        *[json.dumps(d, ensure_ascii=False) for d in defs],
        "</tools>",
        "",
        "To call a tool, output a block in exactly this format (valid JSON, no markdown code fence):",
        f'{TAG_OPEN}{{"name": "<tool name>", "arguments": {{<arguments object>}}}}{TAG_CLOSE}',
        "After the tool call block(s) stop writing; the tool result will be provided in the next turn.",
    ]
    if parallel:
        lines.append("You may output several blocks to call several tools at once.")
    else:
        lines.append("Call at most one tool per turn.")
    if choice == "required":
        lines.append("You MUST call at least one tool in this turn.")
    elif choice == "function" and choice_name:
        lines.append(f"You MUST call the tool named \"{choice_name}\" in this turn.")
    else:
        lines.append("If no tool is needed, just answer normally in plain text.")
    return "\n".join(lines)


def json_block(json_mode: Dict[str, Any]) -> str:
    if json_mode.get("type") == "json_schema" and json_mode.get("schema"):
        return (
            "# Output format\nRespond with ONLY a single valid JSON value that conforms to this JSON Schema. "
            "No prose, no markdown code fence.\n"
            + json.dumps(json_mode["schema"], ensure_ascii=False)
        )
    return ("# Output format\nRespond with ONLY a single valid JSON object. "
            "No prose, no markdown code fence.")


def render_msg(m: Msg) -> str:
    parts: List[str] = []
    if m.role == "tool":
        label = "Tool result"
        if m.tool_call_id:
            label += f" (call_id={m.tool_call_id}"
            label += f", name={m.name})" if m.name else ")"
        return f"[{label}]\n{m.text}"
    if m.text:
        parts.append(m.text)
    for tc in m.tool_calls:
        parts.append(f'{TAG_OPEN}{{"id": {json.dumps(tc.id)}, "name": {json.dumps(tc.name)}, '
                     f'"arguments": {tc.arguments}}}{TAG_CLOSE}')
    return f"[{_NAMES.get(m.role, m.role)}]\n" + "\n".join(parts)


def _active_tools(spec: ChatSpec) -> bool:
    return bool(spec.tools) and spec.tool_choice != "none"


def build_prompt(spec: ChatSpec) -> str:
    """完整对话 -> 一段文本。"""
    msgs = [m for m in spec.messages if m.text or m.tool_calls or m.role == "tool"]
    extras: List[str] = []
    if _active_tools(spec):
        extras.append(tools_block(spec.tools, spec.tool_choice, spec.tool_choice_name, spec.parallel_tool_calls))
    if spec.json_mode:
        extras.append(json_block(spec.json_mode))

    if not extras and len(msgs) == 1 and msgs[0].role == "user":
        return msgs[0].text
    if not msgs and not extras:
        return ""

    parts = [render_msg(m) for m in msgs]
    head = ("Below is the full conversation so far. Reply as the Assistant to the last User/Tool message. "
            "Do not repeat the transcript and do not add a role prefix.")
    out = [head]
    if extras:
        out.append("\n\n".join(extras))
    out.append("\n\n".join(parts))
    return "\n\n".join(out)


def build_continuation_prompt(spec: ChatSpec) -> str:
    """会话复用时只发送上一条 assistant 之后的新消息。"""
    last_a = max((i for i, m in enumerate(spec.messages) if m.role == "assistant"), default=-1)
    tail = [m for m in spec.messages[last_a + 1:] if m.text or m.role == "tool"]
    sub = ChatSpec(**{**spec.__dict__, "messages": tail})
    if len(tail) == 1 and tail[0].role == "user" and not _active_tools(spec) and not spec.json_mode:
        return tail[0].text
    parts = [render_msg(m) for m in tail]
    extras: List[str] = []
    if _active_tools(sub):
        extras.append(tools_block(sub.tools, sub.tool_choice, sub.tool_choice_name, sub.parallel_tool_calls))
    if sub.json_mode:
        extras.append(json_block(sub.json_mode))
    return "\n\n".join(extras + parts)


def count_assistants(spec: ChatSpec) -> int:
    return sum(1 for m in spec.messages if m.role == "assistant")


# --------------------------------------------------------------------------- #
# 工具调用解析
# --------------------------------------------------------------------------- #
_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?|\n?```\s*$")


def _strip_fence(s: str) -> str:
    s = s.strip()
    return _FENCE.sub("", s).strip() if s.startswith("```") else s


def _loads_lenient(s: str) -> Optional[Any]:
    s = _strip_fence(s)
    try:
        return json.loads(s)
    except Exception:
        pass
    i = s.find("{")
    if i >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(s[i:])
            return obj
        except Exception:
            return None
    return None


def parse_tool_call(body: str, names: set) -> Optional[ToolCall]:
    obj = _loads_lenient(body)
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):       # 容错：模型写成 OpenAI 的嵌套形式
        obj = {**obj["function"], "id": obj.get("id")}
    name = obj.get("name") or obj.get("tool")
    if not isinstance(name, str) or (names and name not in names):
        return None
    args = obj.get("arguments", obj.get("parameters", obj.get("input", {})))
    if isinstance(args, str):
        parsed = _loads_lenient(args)
        args = parsed if isinstance(parsed, (dict, list)) else args
    args_s = args if isinstance(args, str) else json.dumps(args if args is not None else {}, ensure_ascii=False)
    return ToolCall(id=new_id("call_"), name=name, arguments=args_s)


class ToolStreamParser:
    """流式地把文本增量拆成 ("text", s) 与 ("tool_call", ToolCall)。"""

    def __init__(self, names: set):
        self.names = names
        self.buf = ""
        self.in_tag = False
        self.seen_call = False

    def _text(self, s: str, out: list):
        if not s:
            return
        if self.seen_call and not s.strip():
            return
        out.append(("text", s))

    def feed(self, delta: str) -> list:
        out: list = []
        self.buf += delta
        while True:
            if not self.in_tag:
                i = self.buf.find(TAG_OPEN)
                if i >= 0:
                    self._text(self.buf[:i], out)
                    self.buf = self.buf[i + len(TAG_OPEN):]
                    self.in_tag = True
                    continue
                # 保留可能是标签前缀的尾部
                keep = 0
                for k in range(min(len(TAG_OPEN) - 1, len(self.buf)), 0, -1):
                    if TAG_OPEN.startswith(self.buf[-k:]):
                        keep = k
                        break
                emit, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                self._text(emit, out)
                return out
            j = self.buf.find(TAG_CLOSE)
            if j < 0:
                return out
            body, self.buf = self.buf[:j], self.buf[j + len(TAG_CLOSE):]
            self.in_tag = False
            tc = parse_tool_call(body, self.names)
            if tc:
                self.seen_call = True
                out.append(("tool_call", tc))
            else:
                self._text(TAG_OPEN + body + TAG_CLOSE, out)

    def finish(self) -> list:
        out: list = []
        if self.in_tag:
            tc = parse_tool_call(self.buf, self.names)
            if tc:
                self.seen_call = True
                out.append(("tool_call", tc))
            else:
                self._text(TAG_OPEN + self.buf, out)
        else:
            self._text(self.buf, out)
        self.buf, self.in_tag = "", False
        return out


# --------------------------------------------------------------------------- #
# JSON 输出清理
# --------------------------------------------------------------------------- #
def clean_json_text(text: str) -> str:
    """去掉代码围栏/前后废话，尽量只留下 JSON；无法解析则原样返回。"""
    s = _strip_fence(text)
    try:
        json.loads(s)
        return s
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s[i:])
                return json.dumps(obj, ensure_ascii=False)
            except Exception:
                continue
    return text.strip()
