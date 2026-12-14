# Enterprise LLM OpenAI API Gateway

An enterprise-grade API gateway that bridges web-authenticated LLM platforms with standard OpenAI-compatible interfaces.

---

## Features

- **Standard OpenAI Interface**: Compatible with `/v1/chat/completions` and `/v1/models`.
- **Real-time Streaming**: Supports Server-Sent Events (SSE) for typewriter streaming effects.
- **Multi-Model Support**: Supports various enterprise-hosted models (GPT, Claude, DeepSeek, GLM, Gemini, etc.).
- **Persistent Session**: Uses Playwright for browser session persistence (`browser_profile/`).
- **Temporary Chat Mode**: Optional temporary chat mode to avoid cluttering chat history.

---

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Server**:
   Run `start_server.bat` or execute:
   ```bash
   python ford_openai_proxy.py
   ```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PORT` | `8000` | Server port |
| `TARGET_LLM_URL` | `https://www.llm.example.com` | Target web platform URL |
| `GATEWAY_DEFAULT_MODEL` | `gpt-o3-mini` | Default model |
| `GATEWAY_HEADLESS` | `0` | Run headlessly (`1` for headless) |
| `GATEWAY_TEMPORARY` | `1` | Use temporary chats (`1` for yes, `0` for no) |
| `GATEWAY_API_KEY` | *(empty)* | Optional API key protection |
