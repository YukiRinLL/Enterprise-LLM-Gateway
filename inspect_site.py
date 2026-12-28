"""
探测脚本：打开浏览器 -> 你手动登录 -> 在聊天框随便发一条消息（比如 "hi"）-> 关闭浏览器窗口。
只记录：页面 DOM 结构摘要、fetch/xhr 请求的 方法/URL/请求体/响应片段。
不记录 cookie、Authorization 等任何请求头。
输出目录: ./probe_output
"""
import asyncio
import json
import os
import time
from playwright.async_api import async_playwright

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_output")
PROFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "browser_profile")
os.makedirs(OUT, exist_ok=True)

DOM_JS = """
() => {
  const out = [];
  const sel = 'textarea, [contenteditable], input, button, [role], form, main, [data-testid], [aria-label]';
  document.querySelectorAll(sel).forEach(el => {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;
    out.push({
      tag: el.tagName.toLowerCase(),
      id: el.id || null,
      role: el.getAttribute('role'),
      type: el.getAttribute('type'),
      aria: el.getAttribute('aria-label'),
      testid: el.getAttribute('data-testid'),
      placeholder: el.getAttribute('placeholder'),
      contenteditable: el.getAttribute('contenteditable'),
      slot: el.getAttribute('data-slot'),
      cls: (el.className && el.className.toString().slice(0, 120)) || null,
      text: (el.innerText || '').slice(0, 60)
    });
  });
  return {url: location.href, title: document.title, elements: out.slice(0, 300)};
}
"""


async def main():
    log_path = os.path.join(OUT, "network.jsonl")
    open(log_path, "w").close()

    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(
            PROFILE, headless=False, no_viewport=True
        )
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()

        async def on_response(resp):
            try:
                req = resp.request
                if req.resource_type not in ("fetch", "xhr"):
                    return
                rec = {
                    "t": time.time(),
                    "method": req.method,
                    "url": resp.url,
                    "status": resp.status,
                    "resp_content_type": resp.headers.get("content-type"),
                    "post": (req.post_data or "")[:3000],
                }
                if req.method != "GET" or "chat" in resp.url or "message" in resp.url:
                    try:
                        body = await resp.text()
                        rec["resp_head"] = body[:2500]
                        rec["resp_len"] = len(body)
                    except Exception as e:
                        rec["resp_head"] = f"<unreadable: {e}>"
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

        page.on("response", on_response)
        await page.goto("https://www.llm.ford.com/")
        print("请在弹出的浏览器里手动登录，然后发一条消息(如 hi)，收到回复后关闭浏览器窗口。")

        snap_n = 0
        while True:
            await asyncio.sleep(5)
            if not ctx.pages:
                break
            try:
                pg = ctx.pages[0]
                data = await pg.evaluate(DOM_JS)
                snap_n += 1
                with open(os.path.join(OUT, "dom_latest.json"), "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=1)
                # 每次页面 URL 变化或元素数明显变化时额外保存快照
                with open(os.path.join(OUT, f"dom_{snap_n:03d}.json"), "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                # 同时保存聊天区域 HTML（去掉 svg/script/style），用于找回复气泡选择器
                html = await pg.evaluate(
                    """() => { const c = document.body.cloneNode(true);
                       c.querySelectorAll('svg,script,style,link').forEach(e=>e.remove());
                       return c.innerHTML.slice(0, 60000); }"""
                )
                with open(os.path.join(OUT, "body_latest.html"), "w", encoding="utf-8") as f:
                    f.write(html)
            except Exception:
                if not ctx.pages:
                    break
        print("完成，结果在", OUT)


asyncio.run(main())
