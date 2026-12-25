# Enterprise LLM API Gateway

An enterprise-grade API gateway that bridges web-authenticated LLM platforms with **OpenAI-compatible** and **Anthropic-compatible** HTTP interfaces, so existing OpenAI SDKs / IDE plugins / LangChain etc. can call the platform directly.

- Uses a persistent Playwright browser profile (`browser_profile/`) to keep the SSO login state — no cookies or tokens stored in code.
- Calls the platform's own tRPC endpoints inside the logged-in page via `fetch` (`generation.create` + `generation.subscribe`) and streams the answer back.
- Entry point is `llm_gateway.py`; the implementation lives in the `gateway/` package.

---

## Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/v1/chat/completions` | POST | OpenAI Chat Completions (stream/non-stream, tool calling, image/file attachments, `n`, `stop`, `max_tokens`, `response_format`, reasoning) |
| `/v1/completions` | POST | Legacy text completion (`prompt` string/array, `n`, `echo`, streaming) |
| `/v1/responses` | POST | OpenAI Responses API (`input`, `instructions`, tool calls, `previous_response_id`, streaming events) |
| `/v1/messages` | POST | Anthropic Messages API (`system`, `tool_use`/`tool_result`, streaming events) |
| `/v1/messages/count_tokens` | POST | Anthropic token estimation |
| `/v1/models` | GET | List available models |
| `/v1/models/{id}` | GET | Query a single model |
| `/health` | GET | Health check (login state, in-flight/queued requests) |

Unsupported endpoints (`/v1/embeddings`, images, audio, `/v1/files`, `/v1/batches`, fine-tuning) return a clear JSON error (HTTP 501, `code: unsupported_endpoint`) instead of a 404 HTML page.

### Notes on upstream capabilities

The target platform only accepts a **single user message** per generation, has no native function calling, no token-limit switch, and does not return real token usage. The gateway therefore emulates these (not native backend abilities):

- **Multi-turn**: flattens the full OpenAI/Anthropic `messages` into one conversation transcript.
- **Tool calling**: injects tool definitions into the prompt, asks the model to emit `<tool_call>{...}</tool_call>`, and parses them back into structured `tool_calls` / `tool_use` (streaming supported too).
- **JSON mode**: instructs the model to output JSON only and strips code fences / surrounding text.
- **`stop` / `max_tokens`**: truncated gateway-side (`max_tokens` estimated by character weight).
- **`usage`**: rough character-based token estimate, not billing data.
- **Reasoning** (`reasoning_content` / Anthropic `thinking`): forwarded if the platform emits `reasoning-delta` events; disable with `GATEWAY_EXPOSE_REASONING=0`.
- **Web search**: append `:online` to the model name, send `X-Gateway-Search: 1`, or use OpenAI `web_search_options` to enable the platform's `search` flag.

---

## Quick Start (Windows)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   playwright install chromium
   ```
2. Start:
   ```cmd
   start_server.bat
   ```
   On first run a browser window opens — complete SSO login there (state saved in `browser_profile/`). Afterwards you can set `GATEWAY_HEADLESS=1` for headless mode.

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `8000` | Server port |
| `HOST` | `127.0.0.1` | Bind address |
| `TARGET_LLM_URL` | `https://www.llm.example.com` | Target web platform URL |
| `GATEWAY_DEFAULT_MODEL` | `gpt-o3-mini` | Default model (unknown models fall back to it) |
| `GATEWAY_HEADLESS` | `0` | `1` for headless mode (requires prior login) |
| `GATEWAY_TEMPORARY` | `1` | `1` uses temporary chats (not saved to platform history) |
| `GATEWAY_API_KEY` | *(empty)* | If set, clients must send `Authorization: Bearer <key>` or `x-api-key`; comma-separated list supported |
| `GATEWAY_STRICT_MODELS` | `0` | `1` returns 404 for unknown models instead of falling back |
| `GATEWAY_MODEL_ALIASES` | *(empty)* | JSON object of custom model aliases, e.g. `{"gpt-5":"gpt-6.1-terra"}` |
| `GATEWAY_CONCURRENCY` | `4` | Max concurrent generations; extra requests queue |
| `GATEWAY_QUEUE_TIMEOUT` | `120` | Queue wait limit (seconds); returns 429 on timeout |
| `GATEWAY_RETRIES` | `1` | Retries when backend fails before producing output |
| `GATEWAY_TIMEOUT` | `180` | Response timeout (seconds) |
| `GATEWAY_IMAGE_POLICY` | `upload` | Image/file input: `upload` attaches it (default), `placeholder` ignores with placeholder text, `error` rejects with 400 |
| `GATEWAY_MAX_FILE_MB` | `50` | Max size per attachment (MB) |
| `GATEWAY_EXPOSE_REASONING` | `1` | Forward reasoning/thinking content |
| `GATEWAY_LOG_LEVEL` | `INFO` | Log level |
| `GATEWAY_LOG_DIR` | `logs` | Log directory (`gateway.log`, auto-rotated) |
| `GATEWAY_LOG_CONTENT_MAX` | `0` | Max body length in logs: `0` full, `>0` truncate, `-1` hide body |
| `GATEWAY_RESPONSE_STORE` | `500` | In-memory store size for Responses `previous_response_id` |

---

## Usage Examples

### OpenAI SDK (Chat Completions)

```python
import openai

client = openai.OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="gpt-6.1-terra",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain what a gateway is in one sentence."},
    ],
)
print(resp.choices[0].message.content)

stream = client.chat.completions.create(
    model="claude-5.5-sonnet",
    messages=[{"role": "user", "content": "Write a short poem."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Tool calling

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get city weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}]
resp = client.chat.completions.create(
    model="gpt-o3-mini",
    messages=[{"role": "user", "content": "What's the weather in Beijing?"}],
    tools=tools,
)
print(resp.choices[0].message.tool_calls)
```

### Responses API

```python
resp = client.responses.create(model="gpt-o3-mini", input="Hello")
print(resp.output_text)
resp2 = client.responses.create(
    model="gpt-o3-mini", input="Continue", previous_response_id=resp.id)
```

### Anthropic-style client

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

### cURL (Chat Completions)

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

## Available Models

Names returned by `/v1/models` (internal ID in parentheses):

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

Append `:online` to any model name to enable web search, e.g. `gpt-o3-mini:online`.

---

## File / Image Upload

Supported by default. The gateway automatically uploads images/files from the request to the target platform and attaches them in `generation.create`'s `files` field:

1. `POST /api/files/presigned` (`{"files":[{"name","size"}]}`) → returns upload `url` and file `id`;
2. `PUT url` (`content-type` + `x-goog-meta-name: <name>`, body is the file bytes);
3. `generation.create` with `files: [{"name","id"}]`.

Supported across protocols:

- **OpenAI Chat / Completions**: `image_url` (`data:` URL or http(s) URL), `input_file`/`file` (`file_data`/`file_url`).
- **Responses API**: `input_image`, `input_file` (`file_data`/`file_url`).
- **Anthropic Messages**: `image` / `document` (`source.type` `base64` or `url`), and attachments inside `tool_result`.

Identical attachments are cached in-process by SHA-256 to avoid re-uploading. Use `GATEWAY_IMAGE_POLICY=placeholder` to ignore attachments, or `error` to reject them.

To re-capture the upload API (e.g. if the platform changes), run `capture_files.py` and upload a file manually in the browser; traffic is written to `probe_output/capture.jsonl`.

---

## Logging

Every request is logged to the console and `logs/gateway.log`, including:

- the raw request body (all parameters);
- model mapping and the final prompt sent to the platform;
- the tRPC payload actually sent to the platform;
- results, duration and errors;
- each log line carries a `request_id` (also returned in the `x-request-id` response header).

Secrets (`Bearer`/`sk-`/`x-api-key`) are redacted automatically; body length is controlled by `GATEWAY_LOG_CONTENT_MAX`.

---

## Tests

```bash
python -m pytest tests -q
```

Tests use a scripted fake backend (`tests/conftest.py::FakeBackend`) to cover all protocols, streaming, tool calling, `stop`/`max_tokens`, concurrency/queueing and retries — no login or browser needed.

---

## Notes

1. Requires network access to the target platform (e.g. via VPN).
2. The login session expires eventually; re-login when needed (`/health` shows `logged_in: false`).
3. Listens on `127.0.0.1` by default; set `GATEWAY_API_KEY` before exposing it.
4. Unsupported sampling parameters (`temperature`, `top_p`, `seed`, etc.) are ignored (logged), not rejected.
