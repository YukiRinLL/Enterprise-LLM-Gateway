"""
Capture the target platform's file upload / web search API traffic into probe_output/capture.jsonl.

Usage:
    python capture_files.py

A browser window opens at TARGET_LLM_URL (reusing the login state in browser_profile/).
Manually do the following, then close the browser window:
    1. Open a new chat, attach an image or a file;
    2. Send a message asking about the attachment;
    3. (Optional) enable web search and send another message.

Only the request URL, method, body/headers (cookies / Authorization are NOT recorded)
and the first 2500 chars of the response for the target host and storage.googleapis.com are logged.
"""
import asyncio
import base64
import json
import os
import time
from urllib.parse import urlparse

from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "probe_output")
PROFILE = os.path.join(HERE, "browser_profile")
TARGET = os.environ.get("TARGET_LLM_URL", "https://www.llm.example.com")
TARGET_HOST = urlparse(TARGET).netloc
HOSTS = (TARGET_HOST, "storage.googleapis.com")
SKIP_HEADERS = {"cookie", "authorization", "x-goog-signature", "set-cookie"}


def _clean_headers(h):
    return {k: v for k, v in (h or {}).items() if k.lower() not in SKIP_HEADERS}


async def main():
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "capture.jsonl")
    open(log_path, "w", encoding="utf-8").close()
    print("Capture file:", log_path)

    def write(rec):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(PROFILE, headless=False, no_viewport=True)
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()

        async def on_request(req):
            try:
                host = urlparse(req.url).netloc
                if not any(h in host for h in HOSTS):
                    return
                buf = b""
                try:
                    buf = req.post_data_buffer() or b""
                except Exception:
                    pass
                body = None
                if buf:
                    try:
                        body = buf.decode("utf-8")
                    except UnicodeDecodeError:
                        body = f"<binary {len(buf)} bytes> b64head=" + base64.b64encode(buf[:120]).decode()
                write({"t": time.time(), "kind": "req", "method": req.method, "url": req.url,
                       "headers": _clean_headers(await req.all_headers()),
                       "body": body, "body_len": len(buf)})
                print("REQ:", req.method, req.url[:110])
            except Exception:
                pass

        async def on_response(resp):
            try:
                req = resp.request
                host = urlparse(resp.url).netloc
                if not any(h in host for h in HOSTS):
                    return
                if req.resource_type not in ("fetch", "xhr") and "storage.googleapis" not in host:
                    return
                try:
                    body = (await resp.text())[:2500]
                except Exception as e:  # noqa: BLE001
                    body = f"<unreadable: {e}>"
                write({"t": time.time(), "kind": "resp", "method": req.method, "url": resp.url,
                       "status": resp.status, "resp_head": body})
                print("RESP:", resp.status, req.method, resp.url[:110])
            except Exception:
                pass

        page.on("request", on_request)
        page.on("response", on_response)
        await page.goto(TARGET + "/")
        print("Upload a file and send a message in the browser, then close the window.")
        try:
            await ctx.wait_for_event("close", timeout=0)
        except Exception:
            pass
    print("Saved to", log_path)


if __name__ == "__main__":
    asyncio.run(main())
