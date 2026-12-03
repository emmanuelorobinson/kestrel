"""Deterministic anti-AI-slop gate for tweet drafts.

Ported from `voice_gate_v3.py`, `voice_gate_v4.py`, `voice_gate_v5.py` and `spark_faithfulness_ok`
in https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5 (MIT; see NOTICE). The patterns and
thresholds are kept as published so the gate matches what the v5 writer was trained against.
Changes: the three files are merged into one module, and `gate()` returns a dataclass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- v3: antithesis, slop, grounding -------------------------------------------------------------

ANTITHESIS_PATTERNS: list[tuple[str, str]] = [
    (
        "not_x_its_y",
        r"\b(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\s+not\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\b",
    ),
    (
        "is_not_x_it_is_y",
        r"\b(?:is|are|was|were)\s+not\s+[^.!?\n]{2,60}[.,;:\n]+\s*(?:it|they|this|that)(?:\s+(?:is|are|was|were)|(?:'s|’s|'re|’re))\b",
    ),
    (
        "isnt_x_its_y",
        r"\b(?:isn't|isn’t|aren't|aren’t|wasn't|wasn’t|weren't|weren’t)\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b",
    ),
    (
        "never_x_it_was_y",
        r"\b(?:was|were|is|are)\s+never\s+[^.!?\n]{2,55}[.,;:\n]+\s*(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b",
    ),
    (
        "not_about_x_about_y",
        r"\bnot\s+(?:just\s+)?about\s+[^.!?\n]{2,55}[.,;:\n]+\s*(?:it(?:'s|’s| is)\s+)?about\b",
    ),
    (
        "not_x_comma_its_y",
        r"\bnot\s+(?:a\s+|an\s+|the\s+)?[A-Za-z0-9\s-]{2,40},\s*(?:it(?:'s|’s| is)|but\s+(?:a|an|the|it))\b",
    ),
    ("double_not_fragments", r"\bnot\s+[A-Za-z0-9\s-]{2,22}\.\s*not\s+[A-Za-z0-9\s-]{2,22}\."),
    ("not_because_because", r"\bnot\s+because\s+[^.!?\n]{3,55}[.,;\n]+\s*(?:it(?:'s|’s| is)\s+)?because\b"),
    (
        "less_x_more_y",
        r"\bless\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30},\s*more\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30}",
    ),
    ("stop_x_start_y", r"\bstop\s+[^.!?\n]{3,45}[.,;\n]+\s*start\s+"),
    ("x_not_y_closer", r"(?:^|\n)[A-Z][^.!\n]{2,28}\.\s+Not\s+[^.!\n]{2,28}\.(?:\s*$|\n)"),
]

BANNED_SLOP_PATTERNS: list[tuple[str, str]] = [
    ("em_dash", r"—"),
    ("hashtag", r"(?:^|\s)#[A-Za-z][A-Za-z0-9_]*"),
    (
        "ai_buzzword",
        r"\b(?:revolutionize|game[- ]changer|tapestry|delve|seamlessly|unlock the power|supercharge|elevate your|in today's fast[- ]paced|paradigm shift|synergy)\b",
    ),
    ("meta_preamble", r"^(?:here(?:'s| is) (?:a |the )?(?:draft|tweet|post)|sure[,!:]|certainly[,!:])"),
    ("emoji_spam", r"[1-9]️⃣|🚨|👇"),
    ("unicode_math", r"[\U0001D400-\U0001D7FF]"),
    ("placeholder", r"@?\[(?:agent|link|name|company|handle|url|product|tool|insert)[^\]]*\]"),
]

MODEL_TOOL_RE = re.compile(
    r"\b(?:Qwen[\w.-]*|Llama[\w.-]*|Mistral[\w.-]*|DeepSeek[\w.-]*|Jarvis[\w.-]*|Mixtral[\w.-]*|Gemma[\w.-]*|"
    r"Phi-[\w.-]+|GPT-\d[\w.-]*|Claude(?:\s+Code|[\s-]?\d[\w.-]*)?|Gemini(?:[\s-]?\d[\w.-]*)?|"
    r"Opus(?:[\s-]?\d[\w.-]*)?|Sonnet(?:[\s-]?\d[\w.-]*)?|Haiku(?:[\s-]?\d[\w.-]*)?|Grok(?:[\s-]?\d[\w.-]*)?|"
    r"Codex|ChatGPT|Inkling[\w.-]*|SOTA)\b",
    flags=re.I,
)
HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{2,25})")
URL_RE = re.compile(r"(?:https?://\S+|\b[a-z0-9-]+\.(?:com|dev|ai|io|org|co|net|app)(?:/\S*)?)", flags=re.I)
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\$?\d+(?:[.,]\d+)?(?:\s*(?:%|x|X|k|K|m|M|b|B|times))?)(?![A-Za-z0-9_])"
)


def has_antithesis(text: str) -> list[str]:
    return [
        f"antithesis:{name}" for name, pat in ANTITHESIS_PATTERNS if re.search(pat, text, flags=re.I | re.S)
    ]


def _extract_prompt_numbers(prompt_text: str) -> set[str]:
    nums: set[str] = set()
    for raw in re.findall(r"\d+(?:\.\d+)?", prompt_text):
        nums.add(raw)
        if "." in raw:
            nums.add(raw.split(".")[0])
    words = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "twelve": "12",
    }
    low = prompt_text.lower()
    for w, d in words.items():
        if re.search(rf"\b{w}\b", low):
            nums.add(d)
    return nums


def factual_grounding_violations(prompt_text: str, draft: str) -> list[str]:
    """Flag @handles, URLs, model names and numbers in the draft that the prompt never gave."""
    if not prompt_text:
        return []
    viols: list[str] = []
    p_low = prompt_text.lower()

    p_handles = {m.lower() for m in HANDLE_RE.findall(prompt_text)}
    for h in HANDLE_RE.findall(draft):
        if h.lower() not in p_handles:
            viols.append(f"invented_handle:@{h}")

    p_urls = {u.lower().rstrip(".,)") for u in URL_RE.findall(prompt_text)}
    for u in URL_RE.findall(draft):
        u_clean = u.lower().rstrip(".,)")
        if u_clean not in p_urls and u_clean not in p_low:
            viols.append(f"invented_url:{u_clean}")

    for m in MODEL_TOOL_RE.findall(draft):
        m_low = m.lower().replace("-", " ")
        stem = m_low.split()[0]
        if m_low not in p_low and stem not in p_low:
            viols.append(f"invented_model:{m}")

    p_nums = _extract_prompt_numbers(prompt_text)
    list_indices: set[str] = set()
    for ln in draft.split("\n"):
        ml = re.match(r"^\s*([1-9])\.\s+", ln)
        if ml:
            list_indices.add(ml.group(1))

    for m in NUM_RE.finditer(draft):
        full = m.group(1).strip()
        num_core = re.sub(r"[^0-9.]", "", full)
        if not num_core:
            continue
        is_mult_or_unit = bool(re.search(r"(?:%|x|X|times|\$|k|K|m|M|b|B)", full))
        is_duration = bool(
            re.match(
                r"^\s*(?:sec|second|min|minute|hour|hr|day|week|wk|month|mo|year|yr)s?\b",
                draft[m.end() :],
                flags=re.I,
            )
        )
        if (
            not is_mult_or_unit
            and not is_duration
            and num_core in list_indices
            and re.match(r"^\.\s", draft[m.end() :])
        ):
            continue
        if num_core in p_nums or num_core.split(".")[0] in p_nums:
            if (
                is_mult_or_unit
                and re.search(r"(?:x|X|times)", full)
                and not re.search(rf"\b{re.escape(num_core)}\s*(?:x|times)\b", p_low)
            ):
                viols.append(f"invented_multiplier:{full}")
            elif "%" in full and f"{num_core}%" not in p_low and f"{num_core.split('.')[0]}%" not in p_low:
                viols.append(f"invented_pct:{full}")
            elif "$" in full and f"${num_core}" not in p_low:
                viols.append(f"invented_dollar:{full}")
            continue
        if is_mult_or_unit or is_duration or num_core not in {"1", "2"}:
            viols.append(f"invented_num:{full}")

    return viols


# --- v4: copywriter templates, coherence (casual lowercase allowed) -------------------------------

COPYWRITER_PATTERNS: list[tuple[str, str]] = [
    ("num1_reason", r"(?:^|\n)\s*the\s+#?1\s+(?:reason|mistake|thing|way)\b"),
    ("heres_how_why", r"(?:^|\n)\s*here(?:'s|’s| is)\s+(?:how|why|what|the\s+\d+[- ]step)\b"),
    ("what_if_pitch", r"(?:^|\n)\s*what\s+if\s+you\s+(?:could|gave|had|stopped|built)\b"),
    ("one_thing_in_common", r"\ball\s+have\s+one\s+thing\s+in\s+common\b"),
    ("takeaway_label", r"(?:^|\n)\s*(?:the\s+)?takeaway(?:\s+changed|\s*:|\s+is)\b"),
    ("let_that_sink", r"\b(?:let\s+that\s+sink\s+in|read\s+that\s+again|think\s+about\s+that)\b"),
    ("the_secret_is", r"(?:^|\n)\s*the\s+(?:secret|truth|reality)\s+(?:is|isn't|wasn't)\b"),
]


def coherence_violations(draft: str, prompt_text: str = "") -> list[str]:
    viols: list[str] = []
    t = draft.strip()
    low = t.lower()

    if len(re.findall(r"\bis the\b", low)) >= 3:
        viols.append("coherence:is_the_chain")
    if len(re.findall(r"\bare the\b", low)) >= 3:
        viols.append("coherence:are_the_chain")

    toks = re.findall(r"[a-z0-9']+", low)
    if len(toks) >= 12:
        trigrams: dict[tuple[str, str, str], int] = {}
        for i in range(len(toks) - 2):
            tg = (toks[i], toks[i + 1], toks[i + 2])
            trigrams[tg] = trigrams.get(tg, 0) + 1
            if trigrams[tg] >= 3:
                viols.append(f"coherence:repeat_3gram:{' '.join(tg)}")
                break

    m_dup = re.search(r"\b([a-z]{3,})\s+\1\b", low)
    if m_dup and m_dup.group(1) not in ("very", "really", "had", "that"):
        viols.append(f"coherence:dup_word:{m_dup.group(1)}")

    if t.endswith(":"):
        viols.append("coherence:dangling_colon")

    if prompt_text:
        p_low = prompt_text.lower()
        if "lora" in p_low and re.search(r"\blores?\b", low):
            viols.append("coherence:typo_lores")
        if "agent" in p_low and re.search(r"\bagnets?\b", low):
            viols.append("coherence:typo_agnets")
        if "kernel" in p_low and re.search(r"\bkernal\b", low):
            viols.append("coherence:typo_kernal")

    return viols


# --- v5: subtle AI crutches ------------------------------------------------------------------------

V5_AI_CRUTCH_PATTERNS: list[tuple[str, str]] = [
    ("why_because_qa", r"(?:^|\n)\s*why\?\s+because\b"),
    ("heres_how_to_do_it", r"\bhere(?:'s|’s| is)\s+how\s+to\s+do\s+it\b"),
    ("label_colon_line", r"(?:^|\n)\s*(?:fix|result|verdict|moral|lesson|tl;?dr)\s*:\s"),
    ("thats_it_closer", r"\bthat(?:'s|’s)\s+it\.\s*that(?:'s|’s)\s+the\b"),
    ("still_underrated_closer", r"\bis\s+still\s+underrated\.?\s*$"),
    ("not_a_closer", r"\bis\s+a\s+[a-z -]{2,24},\s*not\s+a\s+[a-z -]{2,24}\.?\s*$"),
    ("swarm_of_multi_agents", r"\bswarm\s+of\s+multi[- ]agents?\b"),
    ("double_etc", r"\betc\.?\b.*\betc\.?\b"),
]


def crutch_violations(draft: str) -> list[str]:
    viols = [f"copywriter:{n}" for n, p in COPYWRITER_PATTERNS if re.search(p, draft, flags=re.I | re.M)]
    viols += [
        f"ai_crutch:{n}" for n, p in V5_AI_CRUTCH_PATTERNS if re.search(p, draft, flags=re.I | re.M | re.S)
    ]
    return viols


HARD_PREFIXES = ("antithesis:", "copywriter:", "ai_crutch:", "slop:", "coherence:", "invented_")


@dataclass(frozen=True)
class GateResult:
    """`score` is 1.0 clean, 0.5 soft issues only (length/wall of text), 0.0 a hard tell."""

    score: float
    violations: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return self.score == 1.0


def gate(draft: str, prompt_text: str = "") -> GateResult:
    """voice_gate_v5: `prompt_text` is the full writer prompt, so facts it holds count as grounded."""
    t = draft.strip()
    viols: list[str] = []
    if len(t) < 35:
        viols.append("too_short")
    if len(t) > 650:
        viols.append("too_long")
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        viols.append("wrapped_in_quotes")

    viols.extend(has_antithesis(t))
    viols.extend(crutch_violations(t))
    viols.extend(f"slop:{n}" for n, p in BANNED_SLOP_PATTERNS if re.search(p, t, flags=re.I))
    viols.extend(coherence_violations(t, prompt_text))
    viols.extend(factual_grounding_violations(prompt_text, t))

    if len(t) > 360 and "\n" not in t:
        viols.append("wall_of_text")

    if not viols:
        return GateResult(1.0, [])
    hard = any(v.startswith(HARD_PREFIXES) or v in ("too_short", "wrapped_in_quotes") for v in viols)
    return GateResult(0.0 if hard else 0.5, viols)


# --- spark faithfulness ----------------------------------------------------------------------------

STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "have",
    "just",
    "into",
    "your",
    "they",
    "them",
    "about",
    "more",
    "than",
    "when",
    "what",
    "will",
    "been",
    "were",
    "their",
    "there",
    "here",
    "only",
    "some",
    "like",
    "very",
    "also",
    "over",
    "most",
    "much",
    "even",
    "still",
    "make",
    "really",
    "actually",
    "spark",
    "quote",
    "tweeting",
    "rough",
    "note",
    "people",
    "things",
    "thing",
    "good",
    "best",
    "dont",
    "cant",
}


def spark_faithful(spark: str, draft: str) -> bool:
    """At least a third of the spark's content words (or their 5-char stems) survive into the draft."""
    sp_toks = {w for w in re.findall(r"[a-z0-9]{3,}", spark.lower()) if w not in STOPWORDS}
    if len(sp_toks) < 3:
        return True
    dr_low = draft.lower()
    dr_toks = set(re.findall(r"[a-z0-9]{3,}", dr_low))
    hits = sum(1 for w in sp_toks if w in dr_toks or (len(w) >= 5 and w[:5] in dr_low))
    return hits / len(sp_toks) >= 0.33
