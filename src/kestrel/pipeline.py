"""Feed in, ranked drafts out.

feed posts ─► digest (trending terms, reply/quote targets)
           ─► sparks (8–18 word rough notes; from the calling agent, or from the LLM)
           ─► v5 writer, N drafts per spark (local MLX re-train, or the original on Tinker)
           ─► voice gate v5 + spark faithfulness  (deterministic, drops AI tells and invented facts)
           ─► 3-model human detector              (p_human, optional, local)
           ─► logic + engagement judge            (optional, LLM)
           ─► ranked suggestions, saved so they can be marked posted/dismissed
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from .config import Settings
from .detector import Detector, detector_installed, weights_cached
from .feed import Post, PostIn, age_hours, normalize, quote_score, reply_score, trending_terms, velocity
from .gate import gate, spark_faithful
from .llm import ChatLLM
from .mlx_writer import adapter_ready
from .store import Store
from .writer import Kind, Writer, build_prompt, pick_writer


class SparkRequest(BaseModel):
    kind: Kind = Field(default="original", description="original, reply or quote.")
    spark: str = Field(description="8-18 word rough note of the point to make, in the person's own words.")
    target_id: str | None = Field(default=None, description="Feed post id to reply to or quote.")
    target_text: str | None = Field(
        default=None, description="Text of the target post if it is not in the feed store."
    )
    why: str | None = Field(default=None, description="Why this should do well (kept with the suggestion).")


WRITER_TIMEOUT_S = 90.0


class NoWriter(RuntimeError):
    pass


@dataclass
class Engine:
    settings: Settings
    store: Store
    llm: ChatLLM | None
    writer: Writer | None
    detector: Detector | None

    @classmethod
    def from_settings(cls, settings: Settings) -> Engine:
        llm = (
            ChatLLM(settings.llm_api_key, settings.llm_model, settings.llm_base_url)
            if settings.llm_enabled
            else None
        )
        det: Detector | None = None
        if settings.detector == "on" or (settings.detector == "auto" and weights_cached()):
            det = Detector() if detector_installed() else None
        return cls(settings, Store(settings.db_path), llm, pick_writer(settings, llm), det)

    # --- profile ----------------------------------------------------------------------------------

    def profile(self) -> str:
        p = self.settings.profile_path
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def set_profile(self, markdown: str) -> None:
        self.settings.profile_path.write_text(markdown.strip() + "\n", encoding="utf-8")

    # --- feed -------------------------------------------------------------------------------------

    def ingest(self, posts: list[PostIn]) -> dict:
        now = datetime.now(UTC)
        normalized = [normalize(p, now) for p in posts if p.text.strip()]
        new, updated = self.store.upsert_posts(normalized)
        return {
            "received": len(posts),
            "new": new,
            "updated": updated,
            "total_stored": self.store.count_posts(),
        }

    def digest(self, hours: float = 24, limit: int = 12) -> dict:
        now = datetime.now(UTC)
        posts = [p for p in self.store.recent_posts(hours, now) if not p.promoted]
        me = self._my_handle()
        done = self.store.replied_post_ids()
        others = [p for p in posts if p.author.lower() != me and p.id not in done]

        def brief(p: Post, score: float) -> dict:
            age = age_hours(p, now)
            return {
                "id": p.id,
                "url": p.url,
                "author": "@" + p.author,
                "age_h": None if age is None else round(age, 1),
                "likes": p.likes,
                "replies": p.replies,
                "reposts": p.reposts,
                "views": p.views,
                "score": round(score, 2),
                "text": p.text[:400],
                **({"quoted_text": p.quoted_text[:200]} if p.quoted_text else {}),
            }

        top = sorted(others, key=lambda p: -velocity(p, now))[:limit]
        replies = sorted((p for p in others if not p.is_reply), key=lambda p: -reply_score(p, now))[:limit]
        quotes = sorted((p for p in others if not p.is_reply), key=lambda p: -quote_score(p, now))[
            : max(limit // 2, 3)
        ]
        recent_mine = [s["text"] for s in self.store.suggestions(status="posted", days=7, limit=10)]
        return {
            "window_hours": hours,
            "posts_in_window": len(posts),
            "trending_terms": trending_terms(posts, now),
            "top_posts": [brief(p, velocity(p, now)) for p in top],
            "reply_targets": [brief(p, reply_score(p, now)) for p in replies],
            "quote_targets": [brief(p, quote_score(p, now)) for p in quotes],
            "profile": self.profile() or None,
            "recently_posted": recent_mine,
        }

    def _my_handle(self) -> str:
        for line in self.profile().splitlines():
            low = line.lower().strip()
            if low.startswith("handle:"):
                return low.split(":", 1)[1].strip().lstrip("@")
        return ""

    # --- writing ----------------------------------------------------------------------------------

    async def write(
        self,
        requests: list[SparkRequest],
        drafts_per_spark: int = 6,
        keep: int = 3,
        temperature: float = 0.76,
    ) -> list[dict]:
        if self.writer is None:
            raise NoWriter(
                "No writer configured. The local writer needs Apple Silicon, the `local` extra and the "
                "adapter in model/ (git lfs pull) or your own (kestrel train all). Otherwise set TINKER_API_KEY "
                "(the v5 model on Tinker), or an LLM for the fallback: OPENROUTER_API_KEY, or "
                "KESTREL_LLM_BASE_URL for a local OpenAI-compatible server."
            )
        sem = asyncio.Semaphore(4)

        async def one(req: SparkRequest) -> dict:
            async with sem:
                return await self._write_one(req, drafts_per_spark, keep, temperature)

        return list(await asyncio.gather(*[one(r) for r in requests]))

    async def _write_one(self, req: SparkRequest, n: int, keep: int, temperature: float) -> dict:
        target = self.store.get_post(req.target_id) if req.target_id else None
        target_text = req.target_text or (target.text if target else None)
        if req.kind in ("reply", "quote") and not target_text:
            return {
                **self._req_view(req, target),
                "error": "reply/quote needs target_id from the feed or target_text",
            }
        prompt = build_prompt(req.kind, req.spark, target_text)

        passed: list[str] = []
        rejected: dict[str, int] = {}
        seen: set[str] = set()
        temp = temperature
        limit = getattr(self.writer, "timeout_s", WRITER_TIMEOUT_S)
        for _round in range(2):  # a second, hotter round only if the first produced nothing usable
            try:
                # The Tinker SDK retries some failures (e.g. a 402 billing block) forever; cap the wait.
                drafts = await asyncio.wait_for(self.writer.write(prompt, n, temp), limit)
            except TimeoutError:
                return {
                    **self._req_view(req, target),
                    "error": f"writer timed out after {limit:.0f}s ({self.writer.name}); "
                    "check the provider account (Tinker billing, LLM credits or server)",
                }
            except Exception as e:
                return {**self._req_view(req, target), "error": f"writer failed: {e}"}
            for d in drafts:
                norm = " ".join(d.lower().split())
                if not d or norm in seen:
                    continue
                seen.add(norm)
                g = gate(d, prompt)
                if not g.clean:
                    for v in g.violations:
                        key = v.split(":")[0] if ":" in v else v
                        rejected[key] = rejected.get(key, 0) + 1
                    continue
                if not spark_faithful(req.spark, d):
                    rejected["unfaithful_to_spark"] = rejected.get("unfaithful_to_spark", 0) + 1
                    continue
                passed.append(d)
            if passed:
                break
            temp = min(temp + 0.14, 1.0)

        cands = [{"text": d, "p_human": None, "logic_ok": None, "hook": None} for d in passed]
        if cands and self.detector is not None:
            scores = await asyncio.to_thread(self.detector.p_human, [c["text"] for c in cands])
            for c, s in zip(cands, scores, strict=True):
                c["p_human"] = s
            cands.sort(key=lambda c: -(c["p_human"] or 0))
        cands = cands[: max(keep + 1, 4)]
        if cands and self.llm is not None:
            await self._judge(req, target_text, cands)
            cands = [c for c in cands if c["logic_ok"] is not False]
        for c in cands:
            c["score"] = _rank(c)
        cands.sort(key=lambda c: -c["score"])
        cands = cands[:keep]
        for c in cands:
            c["suggestion_id"] = self.store.add_suggestion(
                req.kind,
                target.id if target else req.target_id,
                req.spark,
                c["text"],
                {k: c[k] for k in ("p_human", "logic_ok", "hook", "score")} | {"writer": self.writer.name},
            )
        return {
            **self._req_view(req, target),
            "writer": self.writer.name,
            "drafts_sampled": len(seen),
            "rejected_by_gate": rejected,
            "candidates": cands,
            **(
                {"note": "every draft failed the voice gate; rephrase the spark more plainly"}
                if not cands
                else {}
            ),
        }

    @staticmethod
    def _req_view(req: SparkRequest, target: Post | None) -> dict:
        view: dict = {"kind": req.kind, "spark": req.spark}
        if req.why:
            view["why"] = req.why
        if target:
            view["target"] = {
                "id": target.id,
                "url": target.url,
                "author": "@" + target.author,
                "text": target.text[:280],
            }
        elif req.target_id:
            view["target"] = {"id": req.target_id}
        return view

    async def _judge(self, req: SparkRequest, target_text: str | None, cands: list[dict]) -> None:
        assert self.llm is not None
        listing = "\n\n".join(f"[{i}]\n{c['text']}" for i, c in enumerate(cands))
        context = (
            f'Post being answered:\n"{target_text}"\n\n' if target_text and req.kind != "original" else ""
        )
        msgs = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": f"Kind: {req.kind}\n{context}Spark:\n{req.spark}\n\nDrafts:\n{listing}",
            },
        ]
        try:
            obj = await self.llm.chat_json(msgs, temperature=0.0, max_tokens=800)
        except Exception:
            return
        rows = obj.get("drafts", []) if isinstance(obj, dict) else obj
        for row in rows if isinstance(rows, list) else []:
            try:
                c = cands[int(row["i"])]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            c["logic_ok"] = bool(row.get("makes_sense")) and bool(row.get("faithful"))
            with contextlib.suppress(TypeError, ValueError):
                c["hook"] = max(0.0, min(10.0, float(row.get("hook"))))

    # --- autonomous suggestions -------------------------------------------------------------------

    async def suggest(
        self,
        count: int = 6,
        hours: float = 24,
        kinds: tuple[str, ...] = ("original", "reply", "quote"),
        drafts_per_spark: int = 6,
    ) -> dict:
        if self.llm is None:
            raise NoWriter(
                "Making sparks on its own needs an LLM: OPENROUTER_API_KEY, or KESTREL_LLM_BASE_URL for a "
                "local OpenAI-compatible server. An agent can instead read feed_digest, "
                "write its own sparks, and call write_tweets."
            )
        dg = self.digest(hours)
        if dg["posts_in_window"] == 0:
            return {
                "suggestions": [],
                "note": f"No feed posts captured in the last {hours}h. Capture the feed first.",
            }
        sparks = await self.make_sparks(dg, count, kinds)
        results = await self.write(sparks, drafts_per_spark=drafts_per_spark)
        return {"trending_terms": dg["trending_terms"][:8], "suggestions": results}

    async def make_sparks(self, dg: dict, count: int, kinds: tuple[str, ...]) -> list[SparkRequest]:
        assert self.llm is not None

        def line(p: dict, tag: str) -> str:
            return (
                f"[{tag} {p['id']}] {p['author']} · {p['age_h']}h · {p['likes']} likes · {p['replies']} replies\n"
                f"{p['text']}"
            )

        blocks = []
        if "reply" in kinds:
            blocks.append("Reply targets:\n" + "\n\n".join(line(p, "R") for p in dg["reply_targets"][:8]))
        if "quote" in kinds:
            blocks.append("Quote targets:\n" + "\n\n".join(line(p, "Q") for p in dg["quote_targets"][:5]))
        blocks.append("Top posts:\n" + "\n\n".join(line(p, "T") for p in dg["top_posts"][:8]))
        terms = ", ".join(t["term"] for t in dg["trending_terms"][:12])
        posted = "\n".join(f"- {t}" for t in dg["recently_posted"]) or "(none)"
        user = (
            f"Profile:\n{dg['profile'] or '(none set: stay with what the feed is about)'}\n\n"
            f"Trending in their feed: {terms}\n\nAlready posted this week (do not repeat):\n{posted}\n\n"
            + "\n\n".join(blocks)
            + f"\n\nWrite {count} sparks. Allowed kinds: {', '.join(kinds)}."
        )
        obj = await self.llm.chat_json(
            [{"role": "system", "content": SPARK_SYSTEM}, {"role": "user", "content": user}],
            temperature=0.8,
            max_tokens=1600,
        )
        rows = obj.get("sparks", []) if isinstance(obj, dict) else obj
        out: list[SparkRequest] = []
        for row in rows if isinstance(rows, list) else []:
            try:
                req = SparkRequest.model_validate(row)
            except Exception:
                continue
            if req.kind not in kinds or (req.kind != "original" and not req.target_id):
                continue
            out.append(req)
        return out[:count]

    # --- checking a draft -------------------------------------------------------------------------

    async def check(
        self, text: str, spark: str = "", kind: Kind = "original", target_text: str | None = None
    ) -> dict:
        prompt = build_prompt(kind, spark, target_text) if spark else (target_text or "")
        g = gate(text, prompt)
        out: dict = {"voice_gate": g.score, "violations": g.violations}
        if spark:
            out["faithful_to_spark"] = spark_faithful(spark, text)
        if self.detector is not None:
            out["p_human"] = (await asyncio.to_thread(self.detector.p_human, [text]))[0]
        return out

    def status(self) -> dict:
        return {
            "writer": self.writer.name if self.writer else None,
            "local_writer_adapter": str(self.settings.writer_adapter)
            if adapter_ready(self.settings.writer_adapter)
            else f"missing at {self.settings.writer_adapter} (git lfs pull, or kestrel train all)",
            "llm": f"{self.llm.model} @ {self.settings.llm_base_url}" if self.llm else None,
            "detector": "loaded on first use"
            if self.detector
            else (
                "weights not downloaded (kestrel detector download)"
                if detector_installed()
                else "not installed"
            ),
            "posts_stored": self.store.count_posts(),
            "profile_set": bool(self.profile()),
            "data_dir": str(self.settings.data_dir),
        }


def _rank(c: dict) -> float:
    """p_human and hook as available; with neither, every gate-clean draft ranks the same."""
    parts: list[tuple[float, float]] = []
    if c.get("p_human") is not None:
        parts.append((0.6, c["p_human"]))
    if c.get("hook") is not None:
        parts.append((0.4, c["hook"] / 10.0))
    if not parts:
        return 0.5
    return round(sum(w * v for w, v in parts) / sum(w for w, _ in parts), 4)


JUDGE_SYSTEM = (
    "You review draft X posts for a person before they post. For each draft decide:\n"
    "- makes_sense: complete logical sense, no non-sequitur, broken cause and effect, contradiction or garbled phrasing\n"
    "- faithful: keeps the spark's actual point (and, for a reply or quote, actually responds to that post); "
    "invents no facts\n"
    "- hook: 0-10, how likely people who follow this topic stop, reply or like. Specific, opinionated, funny or "
    "useful beats generic agreement. Engagement bait and dunking score low.\n"
    'Return only JSON: {"drafts": [{"i": 0, "makes_sense": true, "faithful": true, "hook": 7}]}'
)

SPARK_SYSTEM = (
    "You help one person decide what to post on X today, from what is moving in their own feed.\n"
    "Write sparks: 8-18 word rough notes of the point THEY would make, in comma-separated fragments, like\n"
    '  "shipped offline mode, sync conflicts were the hard part, took longer than the whole app"\n'
    '  "everyone benchmarking agents on toy repos, real codebases break them in different ways"\n'
    "A tweet writer turns each spark into the post, so a spark is the idea and facts, never finished prose.\n\n"
    "Rules:\n"
    "- Prefer topics where the feed and the profile overlap. Skip anything the profile says to avoid.\n"
    "- original: the person's own take on something the feed is talking about.\n"
    "- reply: adds something to that post: a concrete detail, a respectful disagreement, or a sharp question. "
    "Never just agreement or praise. Prefer fresh posts that are moving and not yet buried in replies.\n"
    "- quote: a take that only makes sense next to that post.\n"
    "- Use only facts from the posts or the profile. Never invent numbers, names, products or personal "
    "experiences; if the profile does not support an anecdote, use an opinion or a question instead.\n"
    "- No hashtags, no @mentions, no links.\n"
    "- Spread across different topics; do not repeat anything already posted.\n"
    'Return only JSON: {"sparks": [{"kind": "reply", "target_id": "<id from the brackets>", '
    '"spark": "...", "why": "one line on why this should get engagement"}]}. '
    "target_id is null for originals."
)
