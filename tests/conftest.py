"""测试配置：把项目根目录加入 sys.path，并提供假后端与 TestClient。"""
import asyncio
import os
import sys
from typing import Callable, List, Optional

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from gateway.backend import Backend, GenRequest  # noqa: E402
from gateway.config import Config  # noqa: E402
from gateway.errors import BackendError  # noqa: E402


class FakeBackend(Backend):
    """按脚本产出事件的后端；记录收到的 GenRequest 便于断言。"""

    name = "fake"

    def __init__(self):
        self.requests: List[GenRequest] = []
        self.uploads: List[list] = []
        self.script: List[tuple] = [("text", "Hello"), ("text", " world"), ("finish", "stop")]
        self.fail_times = 0
        self.fail_retryable = False
        self.delay = 0.0

    def set_text(self, text: str):
        self.script = [("text", text), ("finish", "stop")] if text else [("finish", "stop")]

    async def healthy(self) -> bool:
        return True

    async def upload_files(self, files):
        import hashlib
        self.uploads.append(list(files))
        return [{"name": f.name, "id": "fake_" + hashlib.sha256(f.data).hexdigest()[:8]} for f in files]

    async def generate(self, req: GenRequest):
        self.requests.append(req)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise BackendError("fake failure", retryable=self.fail_retryable)
        if self.delay:
            await asyncio.sleep(self.delay)
        for kind, data in self.script:
            yield (kind, data)


@pytest.fixture
def backend():
    return FakeBackend()


@pytest.fixture
def make_client(backend):
    from fastapi.testclient import TestClient
    from gateway.app import create_app
    clients = []

    def _make(**cfg_kw):
        cfg = Config(log_dir=os.path.join(ROOT, "tests", "_logs"), **cfg_kw)
        app = create_app(cfg, backend)
        c = TestClient(app)
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)
