# Using kestrel from Outpost (or another remote agent)

This is a worked example of kestrel as a remote MCP server. Any agent host that speaks Streamable HTTP MCP
and can send a bearer token works the same way: run `kestrel serve --http`, put HTTPS in front, and give the
host the URL and token.

An Outpost agent scrolls your X timeline in its own browser and then uses kestrel's tools to decide what you
should post. Outpost talks to kestrel as an **outside tool**: a remote MCP server over Streamable HTTP that
the box calls for the agent. The agent sees the tools as `mcp__ext_kestrel__<tool>`; the address and token
stay on the box.

## What Outpost requires of the server

- `https://` only.
- A public address, **or** a private service on your tailnet that runs on **another** computer than the box.
  Outpost refuses the box's own computer, plain `http`, and home-network addresses.
- Optional auth header value. kestrel requires `Authorization: Bearer <KESTREL_TOKEN>`.
- Results over 64 KB are cut; kestrel's largest reply (`feed_digest`) is about 15 KB.

## 1. Run kestrel on a tailnet computer (e.g. your Mac, when the box is elsewhere)

```bash
cd kestrel
uv run kestrel token                       # copy into .env as KESTREL_TOKEN
# .env: KESTREL_ALLOWED_HOSTS=<this-mac>.<tailnet>.ts.net
uv run kestrel serve --http                # 127.0.0.1:4101, /mcp, /health
tailscale serve --bg 4101                  # https://<this-mac>.<tailnet>.ts.net -> 127.0.0.1:4101
curl https://<this-mac>.<tailnet>.ts.net/health   # {"ok":true}
```

`tailscale serve` gives a valid certificate for the `ts.net` name, which is what Outpost's "On your tailnet"
check needs. Keep the process running (a `launchd` agent or a terminal tab).

If the box runs on this same computer, Outpost will refuse it as a private service. Run kestrel on a
different tailnet machine instead (or run it on a server; see the README, "Running on a server").

## 2. Add it in Outpost

Agent → **Settings** → **Tools & apps** → add a server:

| Field | Value |
| --- | --- |
| Name | `kestrel` |
| URL | `https://<this-mac>.<tailnet>.ts.net/mcp` |
| On your tailnet | on |
| Auth header value | `Bearer <KESTREL_TOKEN>` |

Grant it to the agent that has a browser. New tools start as **Acts** (asks first). These only read or
touch kestrel's own local store, and are safe to mark **Reads**: `feed_extractor`, `feed_digest`,
`get_profile`, `status`, `check_draft`, `ingest_feed`, `write_tweets`, `mark_suggestion`. Leave `set_profile`
and `suggest` as asks first if you want to see those.

## 3. Sign the agent's browser in to X

Use the agent's live screen and take over to sign in to x.com once, or store the login in the vault and let
the agent sign in (`sign_in`). kestrel itself never sees your X password.

## 4. Ask

> Scroll my X home timeline for a few screens, then use kestrel to suggest 5 things I should post or reply
> to today. Don't post anything.

The agent follows kestrel's server instructions: `feed_extractor` (runs the script in its browser if it can
evaluate JavaScript; otherwise it reads the posts on screen), `ingest_feed`, `feed_digest`, then
`write_tweets` with sparks it writes, and sends you the drafts. For a daily version, make it a routine
(Work → Routines), e.g. every weekday at 9:00.

The same text as `.claude/skills/kestrel/SKILL.md` can be added to the agent as a skill (Work → Skills) if you
want the workflow pinned rather than relying on the server's instructions.
