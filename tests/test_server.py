import socket
import threading
import time
from dataclasses import replace

import httpx
import pytest
import uvicorn
from mcp.client import Client

from kestrel.server import build, http_app

from .conftest import FakeLLM  # noqa: F401

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "t", "version": "0"},
    },
}
HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


async def test_tools_over_mcp(make_engine) -> None:
    eng = make_engine(drafts=["offline mode shipped. sync conflicts took longer than the whole app did"])
    async with Client(build(eng)) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {
            "feed_extractor",
            "ingest_feed",
            "feed_digest",
            "write_tweets",
            "suggest",
            "check_draft",
            "mark_suggestion",
            "get_profile",
            "set_profile",
            "status",
        } <= names

        r = await c.call_tool(
            "ingest_feed",
            {
                "posts": [
                    {
                        "author": "@alice",
                        "text": "sync conflicts are the real offline problem",
                        "url": "https://x.com/alice/status/9",
                        "likes": "1.1K",
                        "created_at": "2h",
                    }
                ]
            },
        )
        assert r.structured_content["new"] == 1

        r = await c.call_tool(
            "write_tweets",
            {
                "sparks": [
                    {
                        "kind": "reply",
                        "target_id": "9",
                        "spark": "shipped offline mode, sync conflicts were the hard part, took longer than the whole app",
                    }
                ]
            },
        )
        res = r.structured_content["results"][0]
        assert res["target"]["author"] == "@alice" and len(res["candidates"]) == 1

        r = await c.call_tool(
            "mark_suggestion", {"suggestion_id": res["candidates"][0]["suggestion_id"], "status": "posted"}
        )
        assert r.structured_content["updated"] is True

        r = await c.call_tool("suggest", {})
        assert "KESTREL_LLM_BASE_URL" in r.structured_content["error"]

        js = (await c.call_tool("feed_extractor", {})).structured_content["script"]
        assert 'article[data-testid="tweet"]' in js


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_server(settings, make_engine):
    port = _free_port()
    s = replace(settings, token="secret-token", port=port, allowed_hosts=["mac.tailnet.ts.net"])
    server = uvicorn.Server(
        uvicorn.Config(http_app(s, make_engine(drafts=[])), port=port, log_level="warning")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)


def test_http_requires_token(http_server) -> None:
    assert httpx.get(f"{http_server}/health").json() == {"ok": True}
    r = httpx.post(f"{http_server}/mcp", json=INIT, headers=HEADERS)
    assert r.status_code == 401
    r = httpx.post(f"{http_server}/mcp", json=INIT, headers={**HEADERS, "authorization": "Bearer wrong"})
    assert r.status_code == 401
    r = httpx.post(
        f"{http_server}/mcp", json=INIT, headers={**HEADERS, "authorization": "Bearer secret-token"}
    )
    assert r.status_code == 200, r.text


def test_http_host_allow_list(http_server) -> None:
    auth = {**HEADERS, "authorization": "Bearer secret-token"}
    ok = httpx.post(f"{http_server}/mcp", json=INIT, headers={**auth, "host": "mac.tailnet.ts.net"})
    assert ok.status_code == 200, ok.text
    bad = httpx.post(f"{http_server}/mcp", json=INIT, headers={**auth, "host": "evil.example"})
    assert bad.status_code in (403, 421)


def test_http_refuses_to_start_without_token(settings) -> None:
    with pytest.raises(SystemExit):
        http_app(settings)
