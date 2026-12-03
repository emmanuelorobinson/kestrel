---
name: kestrel
description: Suggest X (Twitter) posts, replies and quote posts from the person's own home feed, without the X API, using kestrel (Inkling-2-Mini tweet writer v5 + anti-AI-slop gate + human detector). Use when the person asks what to tweet or post, wants more engagement on X, wants replies drafted for posts in their feed, or asks to "scroll my twitter/X and suggest posts". Never posts, likes or follows on their behalf.
---

# kestrel: what to post on X, from your own feed

kestrel reads the person's X home timeline (their own signed-in browser, no X API), finds what is moving,
and drafts posts with a model trained to sound like a real person. Drafts with AI tells ("not X, it's Y",
"Here's how...", em-dashes, hashtags) or invented facts are dropped before you see them.

**You never post, like, reply or follow on X.** You show drafts; the person picks and posts them.

## Tools

Prefer the `kestrel` MCP tools (`mcp__kestrel__*`; in Outpost they are `mcp__ext_kestrel__*`). If they are not
connected, use the CLI from the project folder: `uv run --directory <kestrel dir> kestrel <command>`.

| Step | MCP tool | CLI |
| --- | --- | --- |
| What is configured | `status` | `kestrel doctor` |
| Profile (handle, topics, avoid) | `get_profile` / `set_profile` | `kestrel profile [--set FILE]` |
| Read the feed | `feed_extractor` + `ingest_feed` | `kestrel capture --posts 80` |
| What is moving | `feed_digest` | `kestrel digest` |
| Draft from your sparks | `write_tweets` | `kestrel write "spark" [--kind reply --target ID]` |
| Let kestrel pick topics too | `suggest` (needs an LLM on the server) | `kestrel suggest` |
| Score a draft | `check_draft` | `kestrel check "text"` |
| Record the outcome | `mark_suggestion` | `kestrel mark ID posted --url URL` |

## Workflow

1. **status.** Make sure a writer is configured (`writer` is not null). With no writer, tell the person what
   their machine allows and stop: on Apple Silicon with 32 GB+, `uv sync --extra local` and `git lfs pull` (the
   writer LoRA ships in `model/`); otherwise `TINKER_API_KEY` (the original v5 on Tinker), or an LLM for the
   fallback writer (`OPENROUTER_API_KEY`, or `KESTREL_LLM_BASE_URL` for a local OpenAI-compatible server) in
   kestrel's `.env`. The local writer's first call loads ~20 GB and can take a minute.
2. **Profile.** If `get_profile` is empty, ask once for their handle, what they build or care about, and topics
   to avoid, then `set_profile` with a `handle: @name` line. Never invent facts about the person.
3. **Read the feed** (skip if `feed_digest` already shows posts from the last few hours):
   - Easiest: run `kestrel capture --posts 80` with Bash. If it says it is not signed in, ask the person to run
     `! uv run --directory <kestrel dir> kestrel login` once and sign in by hand.
   - With a browser tool on their signed-in Chrome (claude-in-chrome, Playwright, Outpost's browser): open
     `https://x.com/home`, call `feed_extractor`, evaluate its script, scroll a screen, wait 1-2 s, repeat 5-10
     times, then pass everything to `ingest_feed`.
   - A browser that cannot run JS: read the posts on screen and send them to `ingest_feed` (text, author, url,
     counts as shown).
4. **feed_digest.** Pick 4-6 targets:
   - replies to `reply_targets` (fresh, moving, not yet buried); this is where small accounts grow fastest
   - 1-2 originals on `trending_terms` that overlap the profile
   - at most 1 quote of a `quote_targets` post
   Skip anything in `recently_posted`.
5. **Write sparks and call write_tweets.** A spark is the person's point as an 8-18 word rough note in
   fragments: `"shipped offline mode, sync conflicts were the hard part, took longer than the whole app"`.
   Not finished prose (the writer does that). Only facts from the feed post or the profile. A reply must add
   something: a concrete detail, a respectful disagreement, or a sharp question. No hashtags, @mentions or links.
6. **Present** each result: the target (author + link + one line of its text), the best candidate as a quote
   block, then `human` (p_human) and `hook` if present, and one alternative. Say which writer produced it
   (`fallback:` means the general model, not v5). If a spark came back with no candidates, rephrase it more
   plainly and try once more.
7. **After they post**, call `mark_suggestion` (`posted`, with the URL if they share it, or `dismissed`).

If the person edits a draft, run `check_draft` on their version and report any violations plainly.
