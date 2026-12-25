"""网关错误类型，以及 OpenAI / Anthropic 两种错误体格式。"""
from typing import Any, Dict, Optional


class GatewayError(Exception):
    status = 500
    err_type = "server_error"
    code: Optional[str] = None

    def __init__(self, message: str, *, param: Optional[str] = None,
                 code: Optional[str] = None, status: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.param = param
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status


class InvalidRequest(GatewayError):
    status = 400
    err_type = "invalid_request_error"


class AuthFailed(GatewayError):
    status = 401
    err_type = "invalid_request_error"
    code = "invalid_api_key"


class ModelNotFound(GatewayError):
    status = 404
    err_type = "invalid_request_error"
    code = "model_not_found"


class NotSupported(GatewayError):
    status = 501
    err_type = "invalid_request_error"
    code = "unsupported_endpoint"


class RateLimited(GatewayError):
    status = 429
    err_type = "rate_limit_error"
    code = "rate_limit_exceeded"


class BackendError(GatewayError):
    """Enterprise LLM 站点侧的失败。retryable=True 且尚未产出内容时，引擎会自动重试。"""
    status = 502
    err_type = "server_error"

    def __init__(self, message: str, *, retryable: bool = False, **kw):
        super().__init__(message, **kw)
        self.retryable = retryable


class LoginRequired(BackendError):
    status = 503
    code = "login_required"


class BackendTimeout(BackendError):
    status = 504
    code = "timeout"


def openai_error_body(e: GatewayError) -> Dict[str, Any]:
    return {"error": {"message": e.message, "type": e.err_type, "param": e.param, "code": e.code}}


_ANTHROPIC_TYPES = {
    400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
    404: "not_found_error", 429: "rate_limit_error", 529: "overloaded_error",
}


def anthropic_error_type(status: int) -> str:
    return _ANTHROPIC_TYPES.get(status, "api_error")


def anthropic_error_body(e: GatewayError) -> Dict[str, Any]:
    return {"type": "error", "error": {"type": anthropic_error_type(e.status), "message": e.message}}
