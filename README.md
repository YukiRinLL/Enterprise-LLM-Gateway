# FordLLM OpenAI API Gateway

将 Ford 内部企业大模型平台 (`www.llm.ford.com`) 封装为标准兼容的 OpenAI API 接口的轻量级 Python 网关。支持同步调用、流式输出 (`stream=True`)、多轮对话以及多模型切换。

---

## 功能特性

- **标准 OpenAI 接口**：支持 `/v1/chat/completions` 与 `/v1/models`，可直接对接任何支持 OpenAI SDK 的程序、客户端或 IDE 插件。
- **真实流式输出**：通过网关底层与网页端 SSE（Server-Sent Events）对接，支持真正的逐字流式打字机效果。
- **多模型支持**：支持 GPT、Claude、DeepSeek、GLM、Gemini 等多个企业托管模型。
- **登录态持久化**：使用 Playwright 持久化浏览器会话（`browser_profile/`），免去重复登录；支持企业 SSO 身份认证。
- **临时对话模式**：默认启用临时对话 (`temporary=True`)，调用时不会在网页端历史记录中留下杂乱的对话留痕。

---

## 环境要求

- **操作系统**：Windows / Linux / macOS
- **Python**：3.10+ (项目环境位于 `C:\env\python-full\` 或标准 Python)

---

## 快速安装与配置

1. **安装依赖**：
   ```bash
   pip install -r requirements.txt
   ```
   *(依赖包含：`fastapi`, `uvicorn`, `playwright`, `pydantic`, `requests`)*

2. **安装 Playwright 浏览器内核**（首次使用需安装）：
   ```bash
   playwright install chromium
   ```

---

## 启动服务

### 方法一：通过批处理脚本（Windows 推荐）
双击运行根目录下的 `start_server.bat`，或在命令行中执行：
```cmd
start_server.bat
```
*(首次运行会弹出浏览器窗口，请在其中手动完成 FordLLM 账号登录。登录成功后，后续启动可保持无感复用)*

### 方法二：通过命令行启动
```bash
python ford_openai_proxy.py
```

---

## 配置项（环境变量）

可通过设置环境变量自定义网关行为：

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PORT` | `8000` | 网关监听端口 |
| `FORD_LLM_DEFAULT_MODEL` | `gpt-o3-mini` | 默认模型名称 |
| `FORD_LLM_HEADLESS` | `0` | 是否无头运行（`1` 表示后台无界面，需确保已登录过） |
| `FORD_LLM_TEMPORARY` | `1` | 是否为临时对话（`1` 不留网页历史记录，`0` 保留历史记录） |
| `FORD_LLM_API_KEY` | *(空)* | 可选的安全凭证。设置后客户端必须携带对应的 `Authorization: Bearer <key>` |

---

## 调用示例

### 1. Python (OpenAI SDK)

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed"  # 如果未设置 FORD_LLM_API_KEY，填任意值即可
)

# 同步调用
response = client.chat.completions.create(
    model="gpt-6.1-terra",  # 可选: gpt-6.1-terra, claude-5.5-sonnet, deepseek-v4.1-flash, glm-5.3 等
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你好，请自我介绍一下"}
    ]
)
print(response.choices[0].message.content)

# 流式调用 (Stream)
stream_response = client.chat.completions.create(
    model="claude-5.5-sonnet",
    messages=[{"role": "user", "content": "写一首关于春天的短诗"}],
    stream=True
)

for chunk in stream_response:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

### 2. cURL 调用

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer not-needed" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }'
```

---

## 支持的模型列表

可通过请求 `http://localhost:8000/v1/models` 获取完整列表。当前支持并经过验证的模型包括：

- `gpt-6.1-terra`
- `gpt-o3-mini`
- `gpt-o1`
- `claude-5.5-sonnet` / `claude-sonnet`
- `claude-opus`
- `muse-spark`
- `glm-5.3`
- `deepseek-v4.1-flash`
- `gemini-flash`

---

## 注意事项

1. **网络与 VPN**：请确保运行环境能够正常访问公司内网及 `www.llm.ford.com`。
2. **会话过期**：若企业 SSO 登录状态失效，服务日志会提示登录失效，只需重新运行服务并在弹出的浏览器中手动登录一次即可刷新凭证。
3. **安全性**：网关默认监听 `127.0.0.1`（仅本机可访问）。如需局域网共享，请注意配合 `FORD_LLM_API_KEY` 使用，并遵守公司信息安全规范。
