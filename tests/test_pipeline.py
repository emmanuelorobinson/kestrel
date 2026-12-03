from datetime import UTC, datetime, timedelta

import pytest

from kestrel.feed import PostIn
from kestrel.pipeline import NoWriter, SparkRequest
from kestrel.writer import build_prompt

from .conftest import FakeLLM

SPARK = "shipped offline mode, sync conflicts were the hard part, took longer than the whole app"
GOOD_SHORT = "offline mode shipped. sync conflicts took longer than the whole app did"
GOOD_LONG = (
    "finally shipped offline mode\n\nthe sync conflicts were the hard part by far. "
    "took longer than building the whole app in the first place"
)
SLOP = "Offline mode isn't a feature. It's a promise — and sync conflicts are the hard part of the whole app."
INVENTED = "shipped offline mode after 6 months, sync conflicts were the hard part of the whole app"


def _feed():
    now = datetime.now(UTC)
    return [
        PostIn(
            id="100",
            author="alice",
            text="anyone else find sync conflicts are the real offline mode problem?",
            created_at=(now - timedelta(hours=1)).isoformat(),
            likes="1.2K",
            replies=14,
        ),
        PostIn(
            id="101",
            author="bob",
            text="offline mode in our app took forever because of sync conflicts",
            created_at=(now - timedelta(hours=3)).isoformat(),
            likes=80,
            replies=3,
        ),
        PostIn(
            id="102",
            author="me_handle",
            text="my own post",
            created_at=(now - timedelta(hours=1)).isoformat(),
        ),
        PostIn(id="103", author="brand", text="buy now", promoted=True),
    ]


def test_build_prompt_matches_training_formats() -> None:
    assert build_prompt("original", "  a  b ") == "Spark: a b"
    assert build_prompt("quote", "my take", "their post") == 'Quote-tweeting:\n"their post"\n\nSpark: my take'
    assert build_prompt("reply", "my take", "their post").startswith("Quote-tweeting:")


async def test_write_filters_and_ranks(make_engine) -> None:
    eng = make_engine(drafts=[SLOP, GOOD_SHORT, INVENTED, GOOD_LONG, GOOD_SHORT])
    [res] = await eng.write([SparkRequest(spark=SPARK)], drafts_per_spark=5)
    texts = [c["text"] for c in res["candidates"]]
    assert texts == [
        GOOD_LONG,
        GOOD_SHORT,
    ]  # slop and invented "6 months" dropped; dup merged; longer ranks first
    assert res["rejected_by_gate"]["antithesis"] >= 1
    assert "invented_num" in res["rejected_by_gate"]
    assert all(c["suggestion_id"] for c in res["candidates"])
    assert eng.store.suggestions()[0]["spark"] == SPARK


async def test_reply_uses_target_text_and_needs_a_target(make_engine) -> None:
    eng = make_engine(drafts=[GOOD_LONG])
    eng.ingest(_feed())
    [res] = await eng.write([SparkRequest(kind="reply", spark=SPARK, target_id="100")])
    assert res["target"]["author"] == "@alice"
    assert eng.writer.prompts[0].startswith('Quote-tweeting:\n"anyone else find sync conflicts')
    [missing] = await eng.write([SparkRequest(kind="reply", spark=SPARK, target_id="nope")])
    assert "error" in missing


async def test_judge_drops_illogical_and_uses_hook(make_engine) -> None:
    llm = FakeLLM(
        [
            {
                "drafts": [
                    {"i": 0, "makes_sense": False, "faithful": True, "hook": 9},
                    {"i": 1, "makes_sense": True, "faithful": True, "hook": 8},
                ]
            }
        ]
    )
    eng = make_engine(drafts=[GOOD_LONG, GOOD_SHORT], llm=llm)
    [res] = await eng.write([SparkRequest(spark=SPARK)])
    assert [c["text"] for c in res["candidates"]] == [GOOD_SHORT]
    assert res["candidates"][0]["hook"] == 8


async def test_no_writer_is_explained(make_engine) -> None:
    eng = make_engine(drafts=None)
    with pytest.raises(NoWriter):
        await eng.write([SparkRequest(spark=SPARK)])
    with pytest.raises(NoWriter):
        await eng.suggest()


async def test_suggest_end_to_end(make_engine) -> None:
    llm = FakeLLM(
        [
            {
                "sparks": [
                    {"kind": "reply", "target_id": "100", "spark": SPARK, "why": "fresh and moving"},
                    {"kind": "reply", "target_id": None, "spark": "missing target is dropped"},
                    {"kind": "original", "target_id": None, "spark": SPARK},
                ]
            },
            {"drafts": [{"i": 0, "makes_sense": True, "faithful": True, "hook": 7}]},
            {"drafts": [{"i": 0, "makes_sense": True, "faithful": True, "hook": 6}]},
        ]
    )
    eng = make_engine(drafts=[GOOD_LONG], llm=llm)
    eng.set_profile("handle: @me_handle\nBuilds local-first apps.")
    eng.ingest(_feed())
    res = await eng.suggest(count=3)
    kinds = [s["kind"] for s in res["suggestions"]]
    assert kinds == ["reply", "original"]
    spark_prompt = llm.calls[0][1]["content"]
    assert "[R 100]" in spark_prompt and "my own post" not in spark_prompt and "buy now" not in spark_prompt


def test_digest_skips_own_promoted_and_answered(make_engine) -> None:
    eng = make_engine(drafts=[])
    eng.set_profile("handle: @me_handle")
    eng.ingest(_feed())
    sid = eng.store.add_suggestion("reply", "101", "s", "t", {})
    eng.store.set_status(sid, "posted")
    dg = eng.digest()
    ids = {p["id"] for p in dg["reply_targets"]}
    assert ids == {"100"}
    assert dg["recently_posted"] == ["t"]


def test_ingest_refreshes_counts(make_engine) -> None:
    eng = make_engine(drafts=[])
    assert eng.ingest([PostIn(id="1", author="a", text="hello", likes=1)])["new"] == 1
    r = eng.ingest([PostIn(id="1", author="a", text="hello", likes="2K")])
    assert (r["new"], r["updated"]) == (0, 1)
    assert eng.store.get_post("1").likes == 2000


async def test_hanging_writer_times_out(make_engine, monkeypatch) -> None:
    import asyncio

    from kestrel import pipeline

    class Hangs:
        name = "hangs"

        async def write(self, prompt, n, temperature):
            await asyncio.sleep(60)

    monkeypatch.setattr(pipeline, "WRITER_TIMEOUT_S", 0.05)
    eng = make_engine(drafts=[])
    eng.writer = Hangs()
    [res] = await eng.write([SparkRequest(spark=SPARK)])
    assert "timed out" in res["error"]
