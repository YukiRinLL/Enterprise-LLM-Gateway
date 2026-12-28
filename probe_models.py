import asyncio, os, json
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "browser_profile")

async def main():
    async with async_playwright() as p:
        ctx = await p.chromium.launch_persistent_context(PROFILE, headless=True)
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await page.goto("https://www.llm.ford.com/")
        await page.wait_for_timeout(3000)
        
        # 尝试点击或获取模型菜单内容
        models = await page.evaluate("""async () => {
            // 找页面里的按钮或带有模型名字的元素
            const allText = [...document.querySelectorAll('*')].map(e => e.innerText).filter(Boolean);
            return allText.filter(t => t.includes('Terra') || t.includes('Sonnet') || t.includes('Spark') || t.includes('GLM') || t.includes('Deepseek'));
        }""")
        print("Found text:", models)
        await ctx.close()

asyncio.run(main())
