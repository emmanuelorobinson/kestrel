"""MCP server: stdio for local clients (Claude Code, Cursor, ...), Streamable HTTP (bearer token) for remote agents."""

from __future__ import annotations

import hmac
import json
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

from .capture import EXTRACT_JS
from .config import Settings, load_settings
from .feed import PostIn
from .pipeline import Engine, NoWriter, SparkRequest

INSTRUCTIONS = """\
kestrel suggests X posts, replies and quotes from the person's own feed, written by a model trained to
sound like a real person (Inkling-2-Mini tweet writer v5) and filtered for AI tells. It never posts.

Workflow:
1. Get the feed in. If you have a browser on x.com/home, call feed_extractor, run its script in the page,
   scroll, run it again a few times, and pass all results to ingest_feed. Otherwise read posts yourself and
   send them to ingest_feed (text, author, url, counts as shown).
2. Call feed_digest: trending terms, reply targets (fresh, fast, not buried), quote targets, the person's
   profile, and what they posted this week.
3. Either call suggest (kestrel writes the sparks itself), or write sparks yourself and call write_tweets.
   A spark is the person's point as an 8-18 word rough note ("shipped offline mode, sync conflicts were the
   hard part"), never finished prose. Only facts from the feed or profile.
4. Show the person the best candidate per spark with its target link. They choose and post it themselves.
   Then call mark_suggestion with posted or dismissed so kestrel stops suggesting the same thing.
"""

READ = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
LOCAL_WRITE = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
GENERATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)


def build(engine: Engine) -> MCPServer:
    mcp = MCPServer("kestrel", instructions=INSTRUCTIONS, version="0.1.0")

    @mcp.tool(annotations=READ)
    def feed_extractor() -> dict[str, str]:
        """JavaScript that reads the posts rendered on an x.com timeline (run it with your browser's evaluate
        tool on x.com/home, scroll, repeat). Its result can be passed straight to ingest_feed."""
        return {
            "script": EXTRACT_JS,
            "how_to": "Open https://x.com/home. Evaluate the script (it is a function expression; call it). "
            "Scroll about one screen, wait 1-2 s, evaluate again. 5-10 passes is plenty. "
            "Send all returned objects to ingest_feed; duplicates are merged.",
        }

    @mcp.tool(annotations=LOCAL_WRITE)
    def ingest_feed(
        posts: list[PostIn] = Field(description="Posts seen in the feed. Counts may be strings like '1.2K'."),
    ) -> dict[str, int]:
        """Store posts read from the person's X feed. Re-sending a post refreshes its counts."""
        return engine.ingest(posts)

    @mcp.tool(annotations=READ)
    def feed_digest(
        hours: float = Field(default=24, description="Look back this many hours of captured posts."),
        limit: int = Field(default=12, description="Posts per list."),
    ) -> dict[str, Any]:
        """What is moving in the feed: trending terms, top posts, the best reply and quote targets, the
        person's profile, and what they already posted this week. Read this before writing sparks."""
        return engine.digest(hours, limit)

    @mcp.tool(annotations=GENERATE)
    async def write_tweets(
        sparks: list[SparkRequest] = Field(description="One entry per post to draft."),
        drafts_per_spark: int = Field(default=6, ge=1, le=12, description="Samples drawn per spark."),
        keep: int = Field(default=3, ge=1, le=6, description="Best candidates returned per spark."),
    ) -> dict[str, Any]:
        """Draft posts from sparks with the v5 tweet writer, drop drafts with AI tells or invented facts,
        and rank the rest by human-likeness (p_human) and expected engagement (hook)."""
        try:
            return {"results": await engine.write(sparks, drafts_per_spark, keep)}
        except NoWriter as e:
            return {"error": str(e)}

    @mcp.tool(annotations=GENERATE)
    async def suggest(
        count: int = Field(default=6, ge=1, le=12, description="How many suggestions."),
        hours: float = Field(default=24, description="Feed window in hours."),
        kinds: list[Literal["original", "reply", "quote"]] = Field(default=["original", "reply", "quote"]),
    ) -> dict[str, Any]:
        """End to end: pick topics and targets from the feed, write sparks, draft and rank posts.
        Needs an LLM on the server (OPENROUTER_API_KEY or KESTREL_LLM_BASE_URL); otherwise use feed_digest +
        write_tweets."""
        try:
            return await engine.suggest(count=count, hours=hours, kinds=tuple(kinds))
        except NoWriter as e:
            return {"error": str(e)}

    @mcp.tool(annotations=READ)
    async def check_draft(
        text: str = Field(description="A draft post, e.g. one the person wrote themselves."),
        spark: str = Field(default="", description="The point it should make (enables grounding checks)."),
        kind: Literal["original", "reply", "quote"] = "original",
        target_text: str | None = Field(default=None, description="The post it replies to or quotes."),
    ) -> dict[str, Any]:
        """Run the voice gate (AI tells, invented numbers/handles/links) and the human detector on a draft."""
        return await engine.check(text, spark, kind, target_text)

    @mcp.tool(annotations=LOCAL_WRITE)
    def mark_suggestion(
        suggestion_id: str,
        status: Literal["posted", "dismissed"],
        posted_url: str | None = None,
    ) -> dict[str, bool]:
        """Record what the person did with a suggestion, so posted topics and answered posts are not repeated."""
        return {"updated": engine.store.set_status(suggestion_id, status, posted_url)}

    @mcp.tool(annotations=READ)
    def get_profile() -> dict[str, str]:
        """The person's profile: handle, topics, voice notes, things to avoid. Empty if not set."""
        return {"profile": engine.profile()}

    @mcp.tool(annotations=LOCAL_WRITE)
    def set_profile(
        markdown: str = Field(
            description="Free markdown. Include a line 'handle: @name' so their own posts are skipped, "
            "plus topics, what they build, voice notes and topics to avoid."
        ),
    ) -> dict[str, bool]:
        """Replace the person's profile, which steers topics and keeps sparks to facts about them."""
        engine.set_profile(markdown)
        return {"saved": True}

    @mcp.tool(annotations=READ)
    def status() -> dict[str, Any]:
        """Which writer, judge and detector are active, and how many feed posts are stored."""
        return engine.status()

    return mcp


class BearerAuth:
    """Pure ASGI: every request except GET /health needs `Authorization: Bearer <token>`."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope.get("path") == "/health" and scope.get("method") == "GET":
            body = b'{"ok":true}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            return await send({"type": "http.response.body", "body": body})
        got = dict(scope.get("headers") or []).get(b"authorization", b"")
        if not hmac.compare_digest(got, self.expected):
            body = json.dumps({"error": "unauthorized"}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")],
                }
            )
            return await send({"type": "http.response.body", "body": body})
        return await self.app(scope, receive, send)


def http_app(settings: Settings, engine: Engine | None = None):
    if not settings.token:
        raise SystemExit("KESTREL_TOKEN is required for the HTTP server (generate one: kestrel token).")
    engine = engine or Engine.from_settings(settings)
    mcp = build(engine)
    hosts = ["127.0.0.1", "localhost", "[::1]", *settings.allowed_hosts]
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[h for host in hosts for h in (host, f"{host}:*")],
        allowed_origins=[f"{s}://{h}" for h in hosts for s in ("http", "https")]
        + [f"{s}://{h}:*" for h in hosts for s in ("http", "https")],
    )
    app = mcp.streamable_http_app(transport_security=security, host=settings.host)
    return BearerAuth(app, settings.token)


def run_stdio() -> None:
    build(Engine.from_settings(load_settings())).run()


def run_http(settings: Settings) -> None:
    import uvicorn

    uvicorn.run(http_app(settings), host=settings.host, port=settings.port, log_level="info")
