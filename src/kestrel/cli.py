"""kestrel command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
from pathlib import Path

from .config import load_settings


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _show_suggestions(results: list[dict]) -> None:
    for r in results:
        head = r["kind"].upper()
        if t := r.get("target"):
            head += f"  → {t.get('author', '')} {t.get('url') or t.get('id')}"
        print(f"\n── {head}")
        print(f"   spark: {r['spark']}")
        if r.get("why"):
            print(f"   why:   {r['why']}")
        if r.get("error"):
            print(f"   ! {r['error']}")
            continue
        for i, c in enumerate(r.get("candidates", [])):
            bits = [f"id={c['suggestion_id']}"]
            if c.get("p_human") is not None:
                bits.append(f"human={c['p_human']:.2f}")
            if c.get("hook") is not None:
                bits.append(f"hook={c['hook']:.0f}/10")
            print(f"\n   {'★' if i == 0 else ' '} [{' '.join(bits)}]")
            print("     " + c["text"].replace("\n", "\n     "))
        if not r.get("candidates"):
            print(f"   (no draft passed; gate rejections: {r.get('rejected_by_gate')})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="kestrel", description="X post suggestions from your own feed.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Run the MCP server (stdio by default).")
    s.add_argument(
        "--http",
        action="store_true",
        help="Streamable HTTP on KESTREL_HOST:KESTREL_PORT (needs KESTREL_TOKEN).",
    )

    sub.add_parser("login", help="Open the capture browser once to sign in to X.")
    c = sub.add_parser("capture", help="Scroll your home timeline and store what it shows.")
    c.add_argument("--posts", type=int, default=80)
    c.add_argument("--tab", help="Timeline tab to read, e.g. 'Following' (default: whatever is open).")
    c.add_argument("--headless", action="store_true", help="No window (X may refuse; default shows one).")
    c.add_argument("--cdp", help="Attach to a running Chrome instead, e.g. http://127.0.0.1:9222.")

    d = sub.add_parser("digest", help="What is moving in the stored feed.")
    d.add_argument("--hours", type=float, default=24)

    g = sub.add_parser(
        "suggest", help="Capture-free: suggest posts from the stored feed (needs OPENROUTER_API_KEY)."
    )
    g.add_argument("--count", type=int, default=6)
    g.add_argument("--hours", type=float, default=24)
    g.add_argument("--kinds", default="original,reply,quote")
    g.add_argument("--json", action="store_true")

    w = sub.add_parser("write", help="Draft from one spark.")
    w.add_argument("spark")
    w.add_argument("--kind", choices=["original", "reply", "quote"], default="original")
    w.add_argument("--target", help="Feed post id to reply to or quote.")
    w.add_argument("--target-text", help="Text of the post to reply to or quote.")
    w.add_argument("-n", type=int, default=6)
    w.add_argument("--json", action="store_true")

    k = sub.add_parser("check", help="Voice gate + human detector on a draft.")
    k.add_argument("text")
    k.add_argument("--spark", default="")

    m = sub.add_parser("mark", help="Mark a suggestion posted or dismissed.")
    m.add_argument("id")
    m.add_argument("status", choices=["posted", "dismissed"])
    m.add_argument("--url")

    p = sub.add_parser("profile", help="Show the profile, or set it from a file.")
    p.add_argument("--set", metavar="FILE", help="Markdown file to use as the profile ('-' for stdin).")

    det = sub.add_parser("detector", help="Manage the 3-model human detector.")
    det.add_argument("action", choices=["download"])

    t = sub.add_parser(
        "train", help="Re-train the v5 writer LoRA on this Mac (MLX) from the published recipe."
    )
    t.add_argument(
        "stage",
        choices=["sft", "mine", "joint", "eval", "all"],
        help="sft -> mine -> joint is the full recipe (all); eval scores an adapter on the 71 held-out sparks.",
    )
    t.add_argument("--adapter", help="eval: adapter folder (default: the final one; 'base' for no adapter).")
    t.add_argument("--limit", type=int, help="Use only the first N training examples (smoke test).")
    sub.add_parser("token", help="Print a new random bearer token for KESTREL_TOKEN.")
    sub.add_parser("doctor", help="Show what is configured.")

    a = ap.parse_args(argv)
    settings = load_settings()

    if a.cmd == "serve":
        from .server import run_http, run_stdio

        run_http(settings) if a.http else run_stdio()
        return
    if a.cmd == "token":
        print(secrets.token_urlsafe(32))
        return
    if a.cmd == "detector":
        from huggingface_hub import hf_hub_download, snapshot_download

        from .config import DETECTOR_REPO

        print(snapshot_download(DETECTOR_REPO, allow_patterns=["human_detector_v5/*"]))
        hf_hub_download("desklib/ai-text-detector-v1.01", "config.json")
        print("Detector weights cached. KESTREL_DETECTOR=auto will now use them.")
        return
    if a.cmd == "train":
        from .train import Run, free_memory

        run = Run(settings, limit=a.limit)
        if a.stage == "eval":
            adapter = (
                None if a.adapter == "base" else Path(a.adapter).expanduser() if a.adapter else run.final_dir
            )
            _print(run.evaluate(adapter))
            return
        for stage in ("sft", "mine", "joint") if a.stage == "all" else (a.stage,):
            run.log(f"== {stage}")
            _print(getattr(run, stage)())
            free_memory()
        return
    if a.cmd == "login":
        from .capture import login

        asyncio.run(login(settings.browser_profile_dir))
        return

    from .pipeline import Engine, NoWriter, SparkRequest

    engine = Engine.from_settings(settings)

    if a.cmd == "capture":
        from .capture import capture

        posts = asyncio.run(
            capture(
                settings.browser_profile_dir, max_posts=a.posts, tab=a.tab, headless=a.headless, cdp=a.cdp
            )
        )
        _print(engine.ingest(posts))
    elif a.cmd == "digest":
        _print(engine.digest(a.hours))
    elif a.cmd == "doctor":
        _print(engine.status())
    elif a.cmd == "profile":
        if a.set:
            text = sys.stdin.read() if a.set == "-" else Path(a.set).read_text(encoding="utf-8")
            engine.set_profile(text)
        print(engine.profile() or "(no profile; kestrel profile --set profile.md)")
    elif a.cmd == "mark":
        _print({"updated": engine.store.set_status(a.id, a.status, a.url)})
    elif a.cmd == "check":
        _print(asyncio.run(engine.check(a.text, a.spark)))
    else:
        try:
            if a.cmd == "suggest":
                res = asyncio.run(engine.suggest(a.count, a.hours, tuple(a.kinds.split(","))))
                if a.json:
                    _print(res)
                else:
                    if res.get("note"):
                        print(res["note"])
                    _show_suggestions(res["suggestions"])
            elif a.cmd == "write":
                req = SparkRequest(kind=a.kind, spark=a.spark, target_id=a.target, target_text=a.target_text)
                res = asyncio.run(engine.write([req], drafts_per_spark=a.n))
                _print(res) if a.json else _show_suggestions(res)
        except NoWriter as e:
            sys.exit(str(e))


if __name__ == "__main__":
    main()
