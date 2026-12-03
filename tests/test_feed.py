from datetime import UTC, datetime, timedelta

from kestrel.feed import PostIn, normalize, parse_count, parse_time, reply_score, trending_terms

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


def test_parse_count() -> None:
    assert parse_count("1.2K") == 1200
    assert parse_count("3,456") == 3456
    assert parse_count("2M") == 2_000_000
    assert parse_count(17) == 17
    assert parse_count("") is None
    assert parse_count(None) is None
    assert parse_count("Reply") is None


def test_parse_time() -> None:
    assert parse_time("3h", NOW) == NOW - timedelta(hours=3)
    assert parse_time("2026-12-02T10:00:00.000Z", NOW) == datetime(2026, 12, 2, 10, tzinfo=UTC)
    assert parse_time("Dec 1", NOW) is None


def test_normalize_takes_id_from_url_and_strips_at() -> None:
    p = normalize(PostIn(text=" hi there ", author="@alice", url="/alice/status/123?s=20", likes="1.5K"), NOW)
    assert (p.id, p.author, p.text, p.likes) == ("123", "alice", "hi there", 1500)
    assert p.url == "https://x.com/alice/status/123?s=20"


def test_normalize_without_url_hashes_stably() -> None:
    a = normalize(PostIn(text="same", author="bob"), NOW)
    b = normalize(PostIn(text="same", author="@BOB"), NOW)
    assert a.id == b.id and a.id.startswith("h_")


def test_promoted_from_social_context() -> None:
    assert normalize(PostIn(text="buy", author="brand", social_context="Ad"), NOW).promoted


def _post(i: int, author: str, text: str, age_h: float, likes: int, replies: int):
    return normalize(
        PostIn(
            id=str(i),
            text=text,
            author=author,
            created_at=(NOW - timedelta(hours=age_h)).isoformat(),
            likes=likes,
            replies=replies,
        ),
        NOW,
    )


def test_reply_score_prefers_fresh_unburied_posts() -> None:
    fresh = _post(1, "a", "x", 1, 300, 5)
    old = _post(2, "b", "x", 20, 3000, 5)
    buried = _post(3, "c", "x", 1, 300, 900)
    assert reply_score(fresh, NOW) > reply_score(old, NOW)
    assert reply_score(fresh, NOW) > reply_score(buried, NOW)


def test_trending_needs_two_authors() -> None:
    posts = [
        _post(1, "a", "local inference on laptops is getting good", 1, 100, 1),
        _post(2, "b", "tried local inference today, laptops fans screaming", 2, 50, 1),
        _post(3, "a", "my cat ignores me", 1, 9000, 1),
    ]
    terms = [t["term"] for t in trending_terms(posts, NOW)]
    assert "local inference" in terms
    assert "cat" not in terms
