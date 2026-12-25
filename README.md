# FordLLM API Gateway

把 Ford 内部 LLM 门户 (`https://www.llm.ford.com`) 封装成 **OpenAI 兼容** 与 **Anthropic 兼容** 的本地 HTTP API，让你现有的 OpenAI SDK / IDE 插件 / LangChain 等工具可以直接调用。

- 使用 Playwright 持久化浏览器配置 (`browser_profile/`) 保存 SSO 登录态，无需在代码里放 cookie 或 token。
- 在已登录页面内用 `fetch` 调用站点自身的 tRPC 接口 (`generation.create` + `generation.subscribe`)，流式转发回答。
- 入口文件仍是 `ford_openai_proxy.py`，实现位于 `fordgw/` 包。

---

## 支持的接口

| 接口 | 方法 | 说明 |
| :--- | :--- | :--- |
| `/v1/chat/completions` | POST | OpenAI Chat Completions（流式/非流式、工具调用、图片/文件附件、`n`、`stop`、`max_tokens`、`response_format`、推理内容） |
| `/v1/completions` | POST | 旧版文本补全（支持 `prompt` 字符串/数组、`n`、`echo`、流式） |
| `/v1/responses` | POST | OpenAI Responses API（`input`、`instructions`、工具调用、`previous_response_id`、流式事件） |
| `/v1/messages` | POST | Anthropic Messages API（`system`、工具 `tool_use`/`tool_result`、流式事件） |
| `/v1/messages/count_tokens` | POST | Anthropic token 估算 |
| `/v1/models` | GET | 列出可用模型 |
| `/v1/models/{id}` | GET | 查询单个模型 |
| `/health` | GET | 健康检查（登录态、在途/排队请求数） |

未实现的端点（`/v1/embeddings`、图像、语音、`/v1/files`、`/v1/batches`、微调）会返回明确的 JSON 错误（HTTP 501, `code: unsupported_endpoint`），而不是 404 页面。

### 关于上游能力的边界

FordLLM 站点每次生成只接受 **一条用户消息**，没有原生 function calling、没有 token 上限开关、也不会返回真实 token 用量。因此本网关做了如下适配（均为「模拟」而非后端原生能力）：

- **多轮对话**：把完整的 OpenAI/Anthropic `messages` 压平成一段对话记录发给站点（无状态，最稳）。
- **工具调用**：把工具定义注入提示词，要求模型用 `<tool_call>{...}</tool_call>` 输出，再解析回结构化的 `tool_calls` / `tool_use`（流式也支持）。
- **JSON 模式**：通过提示词要求模型只输出 JSON，并在返回时去掉代码围栏/多余文本。
- **`stop` / `max_tokens`**：在网关侧按字符截断（`max_tokens` 按字符权重估算 token）。
- **`usage`**：基于字符的粗略 token 估算，非真实计费数据。
- **推理内容**（`reasoning_content` / Anthropic `thinking`）：若站点返回 `reasoning-delta` 事件则转发，可用 `FORD_LLM_EXPOSE_REASONING=0` 关闭。
- **联网搜索**：模型名加 `:online` 后缀、或请求头 `X-Ford-Search: 1`、或 OpenAI 的 `web_search_options` 可开启站点的 `search` 标志。

---

## 快速开始（Windows）

1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```
2. 启动：
   ```cmd
   start_server.bat
   ```
   首次启动会弹出浏览器，请在窗口中完成 Microsoft SSO 登录（登录态保存在 `browser_profile/`）。登录成功后后续可设 `FORD_LLM_HEADLESS=1` 无头运行。

---

## 配置（环境变量）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PORT` | `8000` | 监听端口 |
| `HOST` | `127.0.0.1` | 监听地址 |
| `FORD_LLM_DEFAULT_MODEL` | `gpt-o3-mini` | 默认模型（未知模型也回退到它） |
| `FORD_LLM_HEADLESS` | `0` | `1` 无头运行（需已登录过） |
| `FORD_LLM_TEMPORARY` | `1` | `1` 用临时对话，不在站点历史留记录 |
| `FORD_LLM_API_KEY` | *(空)* | 设置后客户端必须带 `Authorization: Bearer <key>` 或 `x-api-key`；支持逗号分隔多个 |
| `FORD_LLM_STRICT_MODELS` | `0` | `1` 时未知模型返回 404 而非回退默认 |
| `FORD_LLM_MODEL_ALIASES` | *(空)* | JSON 对象，自定义模型别名，如 `{"gpt-5":"gpt-6.1-terra"}` |
| `FORD_LLM_CONCURRENCY` | `4` | 同时进行的最大生成数，超出排队 |
| `FORD_LLM_QUEUE_TIMEOUT` | `120` | 排队等待上限（秒），超时返回 429 |
| `FORD_LLM_RETRIES` | `1` | 后端在产出内容前失败时的重试次数 |
| `FORD_LLM_TIMEOUT` | `180` | 等待模型响应的超时（秒） |
| `FORD_LLM_IMAGE_POLICY` | `upload` | 遇到图片/文件输入：`upload` 上传为附件（默认），`placeholder` 用占位文本替代，`error` 报 400 |
| `FORD_LLM_MAX_FILE_MB` | `50` | 单个附件大小上限（MB） |
| `FORD_LLM_EXPOSE_REASONING` | `1` | 是否转发推理/思考内容 |
| `FORD_LLM_LOG_LEVEL` | `INFO` | 日志级别 |
| `FORD_LLM_LOG_DIR` | `logs` | 日志目录（`gateway.log`，自动滚动） |
| `FORD_LLM_LOG_CONTENT_MAX` | `0` | 日志中正文截断长度：`0` 完整，`>0` 截断，`-1` 不记录正文 |
| `FORD_LLM_RESPONSE_STORE` | `500` | Responses API `previous_response_id` 内存存储条数 |

---

## 使用示例

### OpenAI SDK（Chat Completions）

```python
import openai

client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="gpt-6.1-terra",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "用一句话解释什么是网关。"},
    ],
)
print(resp.choices[0].message.content)

stream = client.chat.completions.create(
    model="claude-5.5-sonnet",
    messages=[{"role": "user", "content": "写一首五言绝句。"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### 工具调用

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询城市天气",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}]
resp = client.chat.completions.create(
    model="gpt-o3-mini",
    messages=[{"role": "user", "content": "北京今天天气怎么样？"}],
    tools=tools,
)
print(resp.choices[0].message.tool_calls)
```

### Responses API

```python
resp = client.responses.create(model="gpt-o3-mini", input="你好")
print(resp.output_text)
resp2 = client.responses.create(
    model="gpt-o3-mini", input="继续", previous_response_id=resp.id)
```

### Anthropic 风格的客户端

```bash
curl http://localhost:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: not-needed" \
  -d '{
    "model": "claude-5.5-sonnet",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

### cURL（Chat Completions）

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": false
  }'
```

---

## 可用模型

`/v1/models` 返回的名字（括号内为站点内部 ID）：

- `gpt-6.1-terra` (`gpt`)
- `gpt-o3-mini`
- `gpt-o1`
- `gpt-astra`
- `gpt-code`
- `claude-5.5-sonnet` / `claude-sonnet` (`claude-sonnet`)
- `claude-opus`
- `muse-spark`
- `glm-5.3` (`glm`)
- `deepseek-v4.1-flash` (`deepseek`)
- `gemini-flash`

任意模型名后加 `:online` 可开启联网搜索，例如 `gpt-o3-mini:online`。

---

## 日志

每次请求都会记录到控制台和 `logs/gateway.log`，包含：

- 收到的原始请求体（含所有参数）；
- 模型映射、最终发给站点的 prompt；
- 发给 FordLLM 的 tRPC 入参（这是「实际传参内容」）；
- 返回结果、耗时、错误；
- 每条日志带 `request_id`（也通过响应头 `x-request-id` 返回），便于排查。

日志会自动脱敏 `Bearer`/`sk-`/`x-api-key` 等密钥；正文长度可用 `FORD_LLM_LOG_CONTENT_MAX` 控制。

---

## 测试

```bash
python -m pytest tests -q
```

测试用假后端 (`tests/conftest.py::FakeBackend`) 覆盖各协议、流式、工具调用、`stop`/`max_tokens`、并发排队与重试等，不需要登录或浏览器。

---

## 文件 / 图片上传

默认已支持。网关会把请求里的图片/文件自动上传到 FordLLM 站点，再附在 `generation.create` 的 `files` 字段里：

1. `POST /api/files/presigned`（`{"files":[{"name","size"}]}`）→ 拿到上传 `url` 与文件 `id`；
2. `PUT url`（`content-type` + `x-goog-meta-name: <name>`，body 为文件字节）；
3. `generation.create` 附带 `files: [{"name","id"}]`。

支持各协议的附件写法：

- **OpenAI Chat / Completions**：`image_url`（`data:` URL 或 http(s) URL）、`input_file`/`file`（`file_data`/`file_url`）。
- **Responses API**：`input_image`、`input_file`（`file_data`/`file_url`）。
- **Anthropic Messages**：`image` / `document`（`source.type` 为 `base64` 或 `url`），以及 `tool_result` 里的附件。

相同内容的附件会在进程内按 SHA-256 缓存，不重复上传。可用 `FORD_LLM_IMAGE_POLICY=placeholder` 改为忽略附件，或用 `error` 直接拒绝。

如需重新抓取站点上传接口（例如接口变更），可运行 `capture_files.py` 并手动在浏览器里上传一次，记录会写入 `probe_output/capture.jsonl`。

---

## 注意事项

1. 需要能访问 Ford 内网与 VPN；`www.llm.ford.com` 须可达。
2. 登录态会过期，过期后需重新登录（`/health` 会显示 `logged_in: false`）。
3. 默认只监听 `127.0.0.1`；对外开放时请设置 `FORD_LLM_API_KEY`。
4. `temperature`、`top_p`、`seed` 等上游不支持的采样参数会被忽略（会记入日志），不会报错。
