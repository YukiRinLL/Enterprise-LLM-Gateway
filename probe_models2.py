import asyncio, os, json
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "browser_profile")

async def main():
    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(PROFILE, headless=False)
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await page.goto("https://www.llm.ford.com/")
        await page.wait_for_timeout(4000)
        
        # 尝试点击左上角或顶部的模型选择按钮
        # 截图中按钮带有 "GPT-6.1 Terra"
        buttons = await page.query_selector_all("button")
        for b in buttons:
            txt = await b.inner_text()
            if "Terra" in txt or "Model" in txt or "Medium" in txt or "GPT" in txt:
                print("Found button text:", txt)
                try:
                    await b.click()
                    await page.wait_for_timeout(1000)
                    break
                except Exception:
                    pass
        
        # 获取弹出的菜单或所有文本
        menu_text = await page.evaluate("() => document.body.innerText")
        print("Body snippets:", [line for line in menu_text.split('\n') if any(k in line for k in ['Terra', 'Sonnet', 'Spark', 'GLM', 'Deepseek'])])
        await ctx.close()

asyncio.run(main())
