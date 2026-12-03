"""Runs extract_feed.js in a real Chrome against a trimmed copy of the X timeline markup.

This checks the extractor's logic. It cannot prove X's live markup still matches; `kestrel capture`
on a signed-in profile is that check.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from kestrel.capture import EXTRACT_JS
from kestrel.feed import PostIn, normalize

playwright = pytest.importorskip("playwright.async_api")
FIXTURE = Path(__file__).parent / "fixtures" / "timeline.html"


async def test_extracts_posts_from_timeline_markup() -> None:
    async with playwright.async_playwright() as pw:
        try:
            browser = await pw.chromium.launch(channel="chrome", headless=True)
        except Exception:
            try:
                browser = await pw.chromium.launch(headless=True)
            except Exception as e:
                pytest.skip(f"no Chromium available: {e}")
        page = await browser.new_page()
        await page.goto(FIXTURE.as_uri())
        raw = await page.evaluate(EXTRACT_JS)
        await browser.close()

    by_author = {p["author"]: p for p in raw}
    assert set(by_author) == {"alice", "carol_b", "brand", "erin"}

    alice = by_author["alice"]
    assert alice["id"] == "1866000000000000001"
    assert alice["url"] == "https://x.com/alice/status/1866000000000000001"
    assert (alice["replies"], alice["reposts"], alice["likes"], alice["bookmarks"], alice["views"]) == (
        "14",
        "3",
        "1,204",
        "9",
        "52311",
    )
    assert alice["social_context"] == "Bob reposted" and not alice["is_reply"]

    carol = by_author["carol_b"]
    assert carol["text"] == "this is the take"
    assert carol["quoted_text"] == "local models on laptops are good enough now"
    assert carol["has_media"] and carol["reposts"] == "1"

    assert by_author["brand"]["promoted"] and by_author["brand"]["id"] is None
    erin = by_author["erin"]
    assert erin["is_reply"] and erin["url"].endswith("/erin/status/1866000000000000004")

    now = datetime(2026, 12, 2, 12, tzinfo=UTC)
    posts = [normalize(PostIn.model_validate(p), now) for p in raw]
    assert next(p for p in posts if p.author == "alice").likes == 1204
    assert next(p for p in posts if p.author == "erin").likes == 1200
