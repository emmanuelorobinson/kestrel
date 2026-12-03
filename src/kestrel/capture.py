"""Scroll the signed-in home timeline in a real Chromium and keep what it shows. No X API.

`kestrel login` opens a persistent browser profile once so you can sign in by hand; `kestrel capture`
reuses it. With `--cdp` it attaches to a Chrome you already run with --remote-debugging-port instead.
It scrolls at a person's pace and only reads; it never clicks, likes or posts.
"""

from __future__ import annotations

import asyncio
import random
from importlib.resources import files
from pathlib import Path

from .feed import PostIn

EXTRACT_JS = files("kestrel").joinpath("extract_feed.js").read_text(encoding="utf-8")
HOME = "https://x.com/home"


async def _context(profile_dir: Path, headless: bool, cdp: str | None):
    from playwright.async_api import async_playwright

    pw = await async_playwright().start()
    if cdp:
        browser = await pw.chromium.connect_over_cdp(cdp)
        ctx = browser.contexts[0] if browser.contexts else await browser.new_context()
        return pw, ctx, False
    profile_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {"headless": headless, "viewport": {"width": 1280, "height": 1000}}
    try:
        ctx = await pw.chromium.launch_persistent_context(str(profile_dir), channel="chrome", **kwargs)
    except Exception:
        ctx = await pw.chromium.launch_persistent_context(str(profile_dir), **kwargs)
    return pw, ctx, True


async def login(profile_dir: Path) -> None:
    pw, ctx, _owned = await _context(profile_dir, headless=False, cdp=None)
    page = ctx.pages[0] if ctx.pages else await ctx.new_page()
    await page.goto("https://x.com/login")
    print("Sign in to X in the window that opened. Close the window when your home timeline shows.")
    closed = asyncio.Event()
    ctx.on("close", lambda *_: closed.set())
    await closed.wait()
    await pw.stop()


async def capture(
    profile_dir: Path,
    *,
    max_posts: int = 80,
    max_scrolls: int = 40,
    tab: str | None = None,
    headless: bool = False,
    cdp: str | None = None,
) -> list[PostIn]:
    pw, ctx, owned = await _context(profile_dir, headless, cdp)
    try:
        page = await ctx.new_page()
        await page.goto(HOME, wait_until="domcontentloaded")
        if "/login" in page.url or "/i/flow" in page.url:
            raise RuntimeError("Not signed in to X in this browser profile. Run `kestrel login` first.")
        await page.wait_for_selector('article[data-testid="tweet"]', timeout=30_000)
        if tab:
            await page.get_by_role("tab", name=tab).click()
            await page.wait_for_timeout(2500)

        seen: dict[str, dict] = {}
        stale = 0
        for _ in range(max_scrolls):
            batch = await page.evaluate(EXTRACT_JS)
            before = len(seen)
            for p in batch:
                key = p.get("id") or f"{p.get('author')}|{p.get('text', '')[:80]}"
                seen[key] = p  # later reads carry fresher counts
            stale = stale + 1 if len(seen) == before else 0
            if len(seen) >= max_posts or stale >= 4:
                break
            await page.mouse.wheel(0, random.randint(700, 1100))
            await page.wait_for_timeout(random.randint(1100, 2200))
        await page.close()
    finally:
        if owned:
            await ctx.close()
        await pw.stop()
    return [PostIn.model_validate(p) for p in list(seen.values())[:max_posts]]
