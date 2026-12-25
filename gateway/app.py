"""FastAPI 应用：路由、请求 ID、统一错误处理。"""
import time
import uuid
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import anthropic, completions, openai_chat, responses
from .backend import Backend, PlaywrightBackend
from .common import check_auth, read_json, resolve_model
from .config import KNOWN_MODELS, Config
from .engine import Engine
from .errors import (GatewayError, InvalidRequest, ModelNotFound, anthropic_error_body, openai_error_body)
from .logs import logger, request_id_var, setup_logging

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _is_anthropic(path: str) -> bool:
    return path.startswith("/v1/messages") or path.startswith("/anthropic")


def create_app(cfg: Optional[Config] = None, backend: Optional[Backend] = None) -> FastAPI:
    cfg = cfg or Config.from_env()
    setup_logging(cfg)
    backend = backend or PlaywrightBackend(cfg)
    engine = Engine(cfg, backend)
    store = responses.ResponseStore(cfg.response_store_size)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await backend.start()
        yield
        await backend.stop()

    app = FastAPI(title="Enterprise LLM Gateway", lifespan=lifespan)
    app.state.cfg, app.state.engine, app.state.backend = cfg, engine, backend

    # ------------------------------------------------------------------ #
    # 中间件 / 错误处理
    # ------------------------------------------------------------------ #
    @app.middleware("http")
    async def request_id_mw(request: Request, call_next: Callable):
        rid = request.headers.get("x-request-id") or "req_" + uuid.uuid4().hex[:16]
        token = request_id_var.set(rid)
        t0 = time.time()
        try:
            resp = await call_next(request)
        finally:
            logger.info("%s %s 完成 (%.2fs)", request.method, request.url.path, time.time() - t0)
            request_id_var.reset(token)
        resp.headers["x-request-id"] = rid
        return resp

    def error_response(request: Request, e: GatewayError) -> JSONResponse:
        body = anthropic_error_body(e) if _is_anthropic(request.url.path) else openai_error_body(e)
        return JSONResponse(status_code=e.status, content=body)

    @app.exception_handler(GatewayError)
    async def _gw(request: Request, e: GatewayError):
        logger.warning("请求失败 %s: %s", e.status, e.message)
        return error_response(request, e)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, e: StarletteHTTPException):
        ge = GatewayError(str(e.detail), status=e.status_code,
                          code="not_found" if e.status_code == 404 else None)
        ge.err_type = "invalid_request_error" if e.status_code < 500 else "server_error"
        return error_response(request, ge)

    @app.exception_handler(Exception)
    async def _any(request: Request, e: Exception):
        logger.exception("未处理的异常")
        return error_response(request, GatewayError(f"内部错误: {e}"))

    # ------------------------------------------------------------------ #
    # 通用
    # ------------------------------------------------------------------ #
    def model_obj(name: str, now: int):
        return {"id": name, "object": "model", "created": now, "owned_by": "gateway"}

    @app.get("/v1/models")
    async def list_models(request: Request):
        check_auth(request)
        now = int(time.time())
        return {"object": "list", "data": [model_obj(m, now) for m in KNOWN_MODELS]}

    @app.get("/v1/models/{model_id:path}")
    async def get_model(model_id: str, request: Request):
        check_auth(request)
        if cfg.lookup_model(model_id) is None:
            raise ModelNotFound(f"The model `{model_id}` does not exist", param="model")
        return model_obj(model_id, int(time.time()))

    @app.get("/health")
    async def health():
        ok = await backend.healthy()
        return {"status": "ok" if ok else "degraded", "logged_in": ok, "inflight": engine.inflight,
                "queued": engine.waiting, "concurrency": cfg.concurrency}

    @app.get("/")
    async def root():
        return {"service": "Enterprise LLM Gateway", "endpoints": [
            "/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/responses",
            "/v1/messages", "/v1/messages/count_tokens", "/health"]}

    # ------------------------------------------------------------------ #
    # OpenAI Chat Completions
    # ------------------------------------------------------------------ #
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        check_auth(request)
        body = await read_json(request)
        spec = await openai_chat.build_spec(cfg, body, request)
        if body.get("stream"):
            if spec.n > 1:
                raise InvalidRequest("流式输出暂不支持 n>1", param="n")
            gen = await openai_chat.sse_response(engine, cfg, spec, body)
            return StreamingResponse(gen, media_type="text/event-stream", headers=SSE_HEADERS)
        return await openai_chat.complete(engine, cfg, spec, body)

    # 部分客户端会省略 /v1
    app.add_api_route("/chat/completions", chat_completions, methods=["POST"], include_in_schema=False)
    app.add_api_route("/models", list_models, methods=["GET"], include_in_schema=False)

    # ------------------------------------------------------------------ #
    # 旧版 Completions
    # ------------------------------------------------------------------ #
    @app.post("/v1/completions")
    async def legacy_completions(request: Request):
        check_auth(request)
        body = await read_json(request)
        specs = completions.build_specs(cfg, body, request)
        if body.get("stream"):
            gen = await completions.sse_response(engine, specs, body)
            return StreamingResponse(gen, media_type="text/event-stream", headers=SSE_HEADERS)
        return await completions.complete(engine, specs, body)

    # ------------------------------------------------------------------ #
    # Responses API
    # ------------------------------------------------------------------ #
    @app.post("/v1/responses")
    async def create_response(request: Request):
        check_auth(request)
        body = await read_json(request)
        spec = await responses.build_spec(cfg, store, body, request)
        if body.get("stream"):
            gen = await responses.sse_response(engine, store, spec, body)
            return StreamingResponse(gen, media_type="text/event-stream", headers=SSE_HEADERS)
        return await responses.complete(engine, store, spec, body)

    # ------------------------------------------------------------------ #
    # Anthropic Messages
    # ------------------------------------------------------------------ #
    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        check_auth(request)
        body = await read_json(request)
        spec = await anthropic.build_spec(cfg, body, request)
        if body.get("stream"):
            gen = await anthropic.sse_response(engine, cfg, spec)
            return StreamingResponse(gen, media_type="text/event-stream", headers=SSE_HEADERS)
        return await anthropic.complete(engine, cfg, spec)

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count(request: Request):
        check_auth(request)
        body = await read_json(request)
        body.setdefault("max_tokens", 1)
        spec = await anthropic.build_spec(cfg, body, request)
        return {"input_tokens": anthropic.count_tokens(spec)}

    # ------------------------------------------------------------------ #
    # 未实现的端点：返回明确的 OpenAI 风格错误，而不是 404 HTML
    # ------------------------------------------------------------------ #
    from .errors import NotSupported

    def _unsupported(what: str):
        async def h(request: Request):
            check_auth(request)
            raise NotSupported(f"{what} 暂不支持：上游 Enterprise LLM 站点没有对应能力。")
        return h

    for path, what in [("/v1/embeddings", "Embeddings"), ("/v1/images/generations", "图像生成"),
                       ("/v1/audio/transcriptions", "语音转写"), ("/v1/audio/speech", "语音合成"),
                       ("/v1/moderations", "内容审核"), ("/v1/files", "Files"),
                       ("/v1/batches", "Batches"), ("/v1/fine_tuning/jobs", "微调")]:
        app.add_api_route(path, _unsupported(what), methods=["POST", "GET"], include_in_schema=False)

    return app
