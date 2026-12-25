"""日志：控制台 + 滚动文件，带 request id，自动脱敏密钥。"""
import contextvars
import logging
import os
import re
from logging.handlers import RotatingFileHandler

from .config import Config

request_id_var: contextvars.ContextVar = contextvars.ContextVar("request_id", default="-")

logger = logging.getLogger("fordllm")

_REDACT = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{8,}", re.I), r"\1***"),
    (re.compile(r"(sk-[A-Za-z0-9_\-]{6})[A-Za-z0-9_\-]{6,}"), r"\1***"),
    (re.compile(r"(x-api-key['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]{6,}", re.I), r"\1***"),
]


def redact(s: str) -> str:
    for pat, rep in _REDACT:
        s = pat.sub(rep, s)
    return s


class _Filter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.rid = request_id_var.get()
        try:
            record.msg = redact(record.getMessage())
            record.args = ()
        except Exception:
            pass
        return True


_CONTENT_MAX = 0


def clip(s: str) -> str:
    """按 FORD_LLM_LOG_CONTENT_MAX 截断/隐藏正文。"""
    if _CONTENT_MAX < 0:
        return f"<{len(s)} chars hidden>"
    if _CONTENT_MAX > 0 and len(s) > _CONTENT_MAX:
        return s[:_CONTENT_MAX] + f"...<+{len(s) - _CONTENT_MAX} chars>"
    return s


def setup_logging(cfg: Config) -> logging.Logger:
    global _CONTENT_MAX
    _CONTENT_MAX = cfg.log_content_max
    for h in list(logger.handlers):
        logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    logger.setLevel(cfg.log_level)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [%(rid)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    flt = _Filter()
    handlers = [logging.StreamHandler()]
    try:
        os.makedirs(cfg.log_dir, exist_ok=True)
        handlers.append(RotatingFileHandler(
            os.path.join(cfg.log_dir, "gateway.log"),
            maxBytes=cfg.log_max_bytes, backupCount=cfg.log_backups, encoding="utf-8"))
    except OSError:
        pass
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(flt)
        logger.addHandler(h)
    logger.propagate = False
    return logger
