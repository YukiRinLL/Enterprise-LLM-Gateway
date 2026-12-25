"""
抓取 FordLLM 网站「附件/图片上传」和「联网搜索」的真实接口，输出到 probe_output/capture.jsonl。

用法：
    C:\\env\\python-full\\python.exe capture_files.py

运行后会在弹出的浏览器里打开 llm.ford.com（复用 browser_profile 登录态）。
请手动完成以下操作，操作完关闭浏览器窗口即可：
    1. 新建对话，点「附件/上传」上传一张图片或一个文件；
    2. 发送一条消息让它把文件内容/图片描述出来；
    3. （可选）打开联网搜索开关，再发一条消息。

脚本只记录 llm.ford.com 与 storage.googleapis.com 的请求 URL、方法、请求体/头
（不记录 cookie / Authorization 等凭证）和响应前 2500 字符。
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
HOSTS = ("llm.ford.com", "storage.googleapis.com")
SKIP_HEADERS = {"cookie", "authorization", "x-goog-signature", "set-cookie"}


def _clean_headers(h):
    return {k: v for k, v in (h or {}).items() if k.lower() not in SKIP_HEADERS}


async def main():
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, "capture.jsonl")
    open(log_path, "w", encoding="utf-8").close()
    print("抓包文件:", log_path)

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
        await page.goto("https://www.llm.ford.com/")
        print("请在浏览器中上传文件并发送消息，完成后关闭浏览器窗口。")
        try:
            await ctx.wait_for_event("close", timeout=0)
        except Exception:
            pass
    print("已保存到", log_path)


if __name__ == "__main__":
    asyncio.run(main())
