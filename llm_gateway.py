"""
把 https://www.llm.example.com (Enterprise LLM) 封装成 OpenAI / Anthropic 兼容 API。

入口保持不变（start_server.bat 仍然运行本文件），实现已拆分到 gateway/ 包。
环境变量与端点说明见 README.md。
"""
import os
import sys

import uvicorn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from gateway.app import create_app
from gateway.config import Config

cfg = Config.from_env()
app = create_app(cfg)

if __name__ == "__main__":
    uvicorn.run(app, host=cfg.host, port=cfg.port)
