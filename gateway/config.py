"""集中配置：全部来自环境变量。"""
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE_URL = os.environ.get("TARGET_LLM_URL", "https://www.llm.example.com")

# /v1/models 返回的名字 -> 站点后端真正接受的模型 ID
MODEL_MAPPING: Dict[str, str] = {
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
KNOWN_MODELS: List[str] = list(MODEL_MAPPING.keys())


def _bool(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


@dataclass
class Config:
    default_model: str = "gpt-o3-mini"
    headless: bool = False
    temporary: bool = True
    api_keys: List[str] = field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = 8000
    # 模型名处理
    strict_models: bool = False            # True: 未知模型返回 404；False: 回退到默认模型
    model_aliases: Dict[str, str] = field(default_factory=dict)
    # 并发 / 重试 / 超时
    concurrency: int = 4
    queue_timeout: float = 120.0
    retries: int = 1
    request_timeout: float = 180.0
    # 输入
    image_policy: str = "upload"           # upload | placeholder | error
    max_file_mb: int = 50
    # 输出
    expose_reasoning: bool = True
    # 日志
    log_level: str = "INFO"
    log_dir: str = os.path.join(HERE, "logs")
    log_content_max: int = 0               # 0=完整记录 >0=截断 -1=不记录正文
    log_max_bytes: int = 5 * 1024 * 1024
    log_backups: int = 5
    # Responses API 的 previous_response_id 内存存储上限
    response_store_size: int = 500

    @classmethod
    def from_env(cls) -> "Config":
        aliases: Dict[str, str] = {}
        raw = os.environ.get("GATEWAY_MODEL_ALIASES", "").strip()
        if raw:
            try:
                aliases = {str(k): str(v) for k, v in json.loads(raw).items()}
            except Exception:
                aliases = {}
        keys = [k.strip() for k in os.environ.get("GATEWAY_API_KEY", "").split(",") if k.strip()]
        return cls(
            default_model=os.environ.get("GATEWAY_DEFAULT_MODEL", "gpt-o3-mini"),
            headless=_bool("GATEWAY_HEADLESS", "0"),
            temporary=_bool("GATEWAY_TEMPORARY", "1"),
            api_keys=keys,
            host=os.environ.get("HOST", "127.0.0.1"),
            port=_int("PORT", 8000),
            strict_models=_bool("GATEWAY_STRICT_MODELS", "0"),
            model_aliases=aliases,
            concurrency=max(1, _int("GATEWAY_CONCURRENCY", 4)),
            queue_timeout=_float("GATEWAY_QUEUE_TIMEOUT", 120.0),
            retries=max(0, _int("GATEWAY_RETRIES", 1)),
            request_timeout=_float("GATEWAY_TIMEOUT", 180.0),
            image_policy=os.environ.get("GATEWAY_IMAGE_POLICY", "upload").strip().lower(),
            max_file_mb=_int("GATEWAY_MAX_FILE_MB", 50),
            expose_reasoning=_bool("GATEWAY_EXPOSE_REASONING", "1"),
            log_level=os.environ.get("GATEWAY_LOG_LEVEL", "INFO").upper(),
            log_dir=os.environ.get("GATEWAY_LOG_DIR", os.path.join(HERE, "logs")),
            log_content_max=_int("GATEWAY_LOG_CONTENT_MAX", 0),
            log_max_bytes=_int("GATEWAY_LOG_MAX_BYTES", 5 * 1024 * 1024),
            log_backups=_int("GATEWAY_LOG_BACKUPS", 5),
            response_store_size=_int("GATEWAY_RESPONSE_STORE", 500),
        )

    # ------------------------------------------------------------------ #
    def lookup_model(self, name: Optional[str]) -> Optional[str]:
        """返回站点内部模型 ID；无法识别返回 None。"""
        if not name:
            return None
        name = self.model_aliases.get(name, name)
        if name in MODEL_MAPPING:
            return MODEL_MAPPING[name]
        if name in MODEL_MAPPING.values():
            return name
        return None

    def default_site_model(self) -> str:
        return self.lookup_model(self.default_model) or self.default_model
