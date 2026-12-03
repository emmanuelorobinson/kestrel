"""Feed posts: normalising what a browser saw, and ranking what is worth answering."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, Field, field_validator

STATUS_RE = re.compile(r"/([A-Za-z0-9_]{1,15})/status/(\d+)")


def parse_count(raw: object) -> int | None:
    """'1.2K' -> 1200, '3,456' -> 3456, '2M' -> 2000000, '' / None -> None."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int | float):
        return int(raw)
    s = str(raw).strip().replace(",", "").replace(" ", "")
    if not s:
        return None
    m = re.match(r"^(\d+(?:\.\d+)?)([KkMmBb]?)", s)
    if not m:
        return None
    mult = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[m.group(2).lower()]
    return int(float(m.group(1)) * mult)


def parse_time(raw: str | None, now: datetime) -> datetime | None:
    """ISO timestamps, or relative ages as X shows them ('5m', '3h', '2d')."""
    if not raw:
        return None
    s = raw.strip()
    m = re.fullmatch(r"(\d+)\s*([smhd])", s)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {
            "s": timedelta(seconds=n),
            "m": timedelta(minutes=n),
            "h": timedelta(hours=n),
            "d": timedelta(days=n),
        }
        return now - delta[unit]
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


class PostIn(BaseModel):
    """One post as a browser saw it. Only `text` and `author` are required; counts may be strings."""

    text: str = Field(description="The post's text as shown.")
    author: str = Field(description="Author handle, with or without @.")
    author_name: str | None = None
    url: str | None = Field(default=None, description="https://x.com/<handle>/status/<id>, if known.")
    id: str | None = Field(default=None, description="Status id; taken from the url when missing.")
    created_at: str | None = Field(default=None, description="ISO time, or an age like '3h'.")
    replies: int | str | None = None
    reposts: int | str | None = None
    likes: int | str | None = None
    views: int | str | None = None
    bookmarks: int | str | None = None
    quoted_text: str | None = Field(default=None, description="Text of the post it quotes, if any.")
    is_reply: bool = False
    has_media: bool = False
    promoted: bool = False
    social_context: str | None = Field(default=None, description="e.g. 'Alex reposted', 'Pinned'.")

    @field_validator("author")
    @classmethod
    def _strip_at(cls, v: str) -> str:
        return v.strip().lstrip("@")


class Post(BaseModel):
    id: str
    url: str | None
    author: str
    author_name: str | None
    text: str
    created_at: datetime | None
    captured_at: datetime
    replies: int | None
    reposts: int | None
    likes: int | None
    views: int | None
    bookmarks: int | None
    quoted_text: str | None
    is_reply: bool
    has_media: bool
    promoted: bool


def normalize(p: PostIn, now: datetime | None = None) -> Post:
    now = now or datetime.now(UTC)
    pid, url = p.id, p.url
    if url and not url.startswith("http"):
        url = "https://x.com" + (url if url.startswith("/") else "/" + url)
    if url and (m := STATUS_RE.search(url)):
        pid = pid or m.group(2)
    if not pid:
        pid = "h_" + hashlib.sha256(f"{p.author.lower()}\n{p.text.strip()}".encode()).hexdigest()[:16]
    if not url and pid.isdigit():
        url = f"https://x.com/{p.author}/status/{pid}"
    promoted = p.promoted or (p.social_context or "").strip().lower() in ("ad", "promoted")
    return Post(
        id=pid,
        url=url,
        author=p.author,
        author_name=p.author_name,
        text=p.text.strip(),
        created_at=parse_time(p.created_at, now),
        captured_at=now,
        replies=parse_count(p.replies),
        reposts=parse_count(p.reposts),
        likes=parse_count(p.likes),
        views=parse_count(p.views),
        bookmarks=parse_count(p.bookmarks),
        quoted_text=(p.quoted_text or None),
        is_reply=p.is_reply,
        has_media=p.has_media,
        promoted=promoted,
    )


# --- ranking ---------------------------------------------------------------------------------------


def age_hours(p: Post, now: datetime) -> float | None:
    if p.created_at is None:
        return None
    return max((now - p.created_at).total_seconds() / 3600.0, 0.0)


def engagement(p: Post) -> float:
    return (p.likes or 0) + 2.0 * (p.reposts or 0) + 2.0 * (p.replies or 0) + 1.5 * (p.bookmarks or 0)


def velocity(p: Post, now: datetime) -> float:
    """Weighted engagement per hour. Unknown age counts as 12h."""
    age = age_hours(p, now)
    return engagement(p) / ((12.0 if age is None else age) + 0.5)


def reply_score(p: Post, now: datetime) -> float:
    """High where a reply is still seen: fast-moving, fresh, and not yet buried under replies."""
    age = age_hours(p, now)
    fresh = math.exp(-(12.0 if age is None else age) / 6.0)
    crowd = 1.0 + (p.replies or 0) / 40.0
    return velocity(p, now) * fresh / crowd


def quote_score(p: Post, now: datetime) -> float:
    age = age_hours(p, now)
    fresh = math.exp(-(12.0 if age is None else age) / 18.0)
    return (velocity(p, now) + 3.0 * (p.reposts or 0) / 10.0) * fresh


TERM_STOP = set(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "let",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "im",
        "ive",
        "dont",
        "cant",
        "wont",
        "thats",
        "its",
        "youre",
        "theyre",
        "isnt",
        "arent",
        "didnt",
        "doesnt",
        "get",
        "got",
        "gets",
        "like",
        "really",
        "one",
        "two",
        "also",
        "still",
        "even",
        "much",
        "many",
        "make",
        "makes",
        "made",
        "going",
        "go",
        "see",
        "know",
        "think",
        "thing",
        "things",
        "people",
        "way",
        "new",
        "just",
        "today",
        "time",
        "now",
        "ever",
        "every",
        "day",
        "week",
        "year",
        "good",
        "great",
        "lol",
        "yeah",
        "yes",
        "ok",
        "okay",
    ]
)
WORD_RE = re.compile(r"[a-z][a-z0-9'+.-]{2,}")


def _terms(text: str) -> set[str]:
    text = re.sub(r"https?://\S+|@\w+", " ", text.lower())
    words = [w.strip(".'-") for w in WORD_RE.findall(text)]
    words = [w for w in words if len(w) >= 3 and w not in TERM_STOP]
    grams = set(words)
    grams |= {f"{a} {b}" for a, b in itertools.pairwise(words)}
    return grams


def trending_terms(posts: list[Post], now: datetime, limit: int = 15) -> list[dict]:
    """Terms that several authors are using at once, weighted by how much those posts moved."""
    weight: Counter[str] = Counter()
    authors: dict[str, set[str]] = defaultdict(set)
    for p in posts:
        if p.promoted:
            continue
        w = 1.0 + math.log1p(velocity(p, now))
        for t in _terms(p.text):
            weight[t] += w
            authors[t].add(p.author.lower())
    ranked = [(t, s) for t, s in weight.items() if len(authors[t]) >= 2]
    ranked.sort(key=lambda x: (-x[1], x[0]))
    out: list[dict] = []
    for t, s in ranked:
        # Drop a unigram when a bigram containing it already made the list with similar weight.
        if " " not in t and any(t in o["term"].split() for o in out):
            continue
        out.append({"term": t, "authors": len(authors[t]), "weight": round(s, 2)})
        if len(out) >= limit:
            break
    return out
