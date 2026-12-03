"""Re-train the v5 tweet writer LoRA on this Mac, following the published recipe.

The v5 LoRA itself only exists as a Tinker sampler checkpoint, which Tinker does not let anyone
download. Its recipe and data are public (MIT): `train_writer_v5.py`, `polish_writer_v5_rest.py` and
METHODOLOGY.md in poseljacob/Inkling-2-Mini-tweet-v5, data in poseljacob/tweet-human-vs-ai-v5.
This module repeats it with MLX:

  sft    619 spark -> real human tweet pairs, LoRA rank 32, 3 epochs, batch 16, Adam(0.9, 0.95),
         lr 9e-5 x max(0.25, 1 - (epoch-1)/3) per epoch                       (stage 1)
  mine   8 drafts/spark at temp 0.76 over 260 shuffled training sparks from the SFT adapter; keep drafts
         that pass voice gate v5 + spark faithfulness, then p_human >= 0.55, top 3 per spark, then the
         base model's logic & faithfulness check; keep the best per spark          (stage 2)
  joint  a fresh LoRA on 619 human tweets + the winners twice, 3 epochs, batch 24, lr 9e-5 schedule
                                                                                 (stage 3, "rest-final")
  eval   one draft per held-out spark (n=71, temp 0.72): gate, faithfulness, p_human

Differences from the original, by necessity: the companion hit predictor is not published, so mining
picks the logic-passing draft with the highest p_human (the original used 0.70 p_human + 0.30
predicted wins) and eval has no `pred_win` term. Loss is the token mean (Tinker's is a sum; Adam is
scale-invariant). The LoRA follows Tinker's layout (attention, LM head and shared-outer LoRA on every routed
expert, 371M parameters at rank 32; see `lora.py`). The first local run (2026-12-02) put LoRA on the attention
and linear layers only (22M) and scored 27.4% mean p_human against the published 40.5%; the second, with this
layout (2026-12-03), scored 35.8% after SFT (published 36.0%) and 34.0% final.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .gate import gate, spark_faithful
from .mlx_writer import MLXModel, reply_text
from .writer import WRITER_V5_SYSTEM

DATASET_REPO = "poseljacob/tweet-human-vs-ai-v5"
SEED = 2026

# Verbatim from train_writer_v5.py.
LOGIC_CHECK_SYSTEM = (
    "You are a strict editor checking whether a draft X post makes complete logical sense and accurately reflects "
    "the author's intended point from the input spark. Reject ANY tweet with non-sequiturs, broken cause-and-effect, "
    "contradictions, dropped key contrast (e.g. 'wonder why employees are using AI' instead of 'debating security'), "
    "or garbled phrasing. "
    'Return ONLY strict JSON: {"makes_sense": true/false, "faithful": true/false}.'
)

# Published results for comparison (METHODOLOGY.md / model card).
PUBLISHED = {"sft": {"mean_p_human_v5_pct": 36.0}, "final": {"mean_p_human_v5_pct": 40.5}}

Log = Callable[[str], None]


@dataclass
class Recipe:
    rank: int = 32
    alpha: float = 32.0
    sft_epochs: int = 3
    sft_batch: int = 16
    sft_lr: float = 9.0e-5
    mine_n: int = 260
    mine_samples: int = 8
    mine_temp: float = 0.76
    min_p_human: float = 0.55
    joint_epochs: int = 3
    joint_batch: int = 24
    joint_lr: float = 9.0e-5
    eval_temp: float = 0.72


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def fetch_data(dest: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in ("writer_train_v5.jsonl", "writer_eval_v5.jsonl"):
        p = Path(hf_hub_download(DATASET_REPO, name, repo_type="dataset", local_dir=dest))
        out.append(load_jsonl(p))
    return out[0], out[1]


# ---------------------------------------------------------------- training


def encode_example(rt: MLXModel, prompt: str, target: str) -> tuple[list[int], int]:
    """Token ids of the full conversation and where the model turn starts (loss is on the turn only).

    Matches tinker-cookbook's build_supervised_example: weights cover `<|message_model|>` through the
    closing `<|content_model_end_sampling|>`.
    """
    head = rt.encode(rt.chat_prompt(WRITER_V5_SYSTEM, prompt))
    full = rt.encode(rt.chat_prompt(WRITER_V5_SYSTEM, prompt, target))
    if full[: len(head)] != head:
        raise ValueError("chat template is not prefix-stable; cannot mask the prompt")
    return full, len(head)


def collate(batch: list[tuple[list[int], int]]) -> tuple[list[list[int]], list[list[int]], list[list[float]]]:
    """Right-padded next-token inputs, targets and loss mask (1 on the model turn's tokens only)."""
    width = max(len(ids) for ids, _ in batch) - 1
    inp, tgt, msk = [], [], []
    for ids, cut in batch:
        pad = width - (len(ids) - 1)
        inp.append(ids[:-1] + [0] * pad)
        tgt.append(ids[1:] + [0] * pad)
        # position j predicts ids[j + 1]; the model turn starts at ids[cut]
        msk.append([1.0 if j + 1 >= cut else 0.0 for j in range(len(ids) - 1)] + [0.0] * pad)
    return inp, tgt, msk


def attach_lora(model, recipe: Recipe) -> dict[str, int]:
    """Tinker's layout: attention, LM head and the routed experts (see `lora.py`)."""
    from . import lora

    return lora.attach(model, rank=recipe.rank, alpha=recipe.alpha)


def _reference_banded_mask(rel, proj, q_offset, S, sliding, rel_extent, left_padding=None, shape_ref=None):
    """mlx-vlm's pure-MLX branch of Inkling's `banded_additive_mask` (differentiable)."""
    import mlx.core as mx

    B, LQ, H, _ = rel.shape
    dtype = rel.dtype
    rl = (rel @ proj).transpose(0, 2, 1, 3)
    dist = (mx.arange(LQ) + int(q_offset))[:, None] - mx.arange(int(S))[None, :]
    gidx = mx.broadcast_to(mx.clip(dist, 0, int(rel_extent) - 1)[None, None], (B, H, LQ, int(S)))
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= int(rel_extent))[None, None], mx.array(0.0, dtype), pb)
    masked = dist < 0
    if int(sliding) > 0:
        masked = masked | (dist >= int(sliding))
    mask = mx.where(masked[None, None], mx.array(-1e30, dtype), pb)
    if left_padding is not None:
        valid = mx.arange(int(S))[None, :] >= left_padding[:, None]
        mask = mx.where(valid[:, None, None, :], mask, mx.array(-1e30, dtype))
    return mask.astype(dtype)


@contextmanager
def differentiable_attention():
    """Inkling's relative-position attention mask runs as a Metal kernel with no backward pass
    ("[Primitive::vjp] Not implemented for CustomKernel"). Swap in the reference branch while training."""
    from mlx_vlm.models.inkling import language as v1
    from mlx_vlm.models.inkling2 import language as v2

    saved = [(m, m.banded_additive_mask) for m in (v1, v2)]
    for m, _ in saved:
        m.banded_additive_mask = _reference_banded_mask
    try:
        yield
    finally:
        for m, fn in saved:
            m.banded_additive_mask = fn


# Activation memory is ~40 MB per token on top of the ~20 GB of weights and ~7 GB of LoRA factors,
# gradients and Adam state. 300 padded tokens per backward pass peaks near 42 GB (44 GB for the longest
# single example, 435 tokens), which fits a 48 GB Mac. Larger batches accumulate gradients, so the budget
# changes speed and memory, not the result; raise it on a 64 GB+ Mac with KESTREL_TRAIN_TOKENS.
TOKEN_BUDGET = int(os.environ.get("KESTREL_TRAIN_TOKENS") or 300)


def micro_batches(
    batch: list[tuple[list[int], int]], budget: int = TOKEN_BUDGET
) -> list[list[tuple[list[int], int]]]:
    """Split one optimizer batch into micro-batches whose padded size (rows x longest) fits the budget."""
    out: list[list[tuple[list[int], int]]] = []
    cur: list[tuple[list[int], int]] = []
    for ex in sorted(batch, key=lambda e: len(e[0])):
        if cur and (len(cur) + 1) * len(ex[0]) > budget:
            out.append(cur)
            cur = []
        cur.append(ex)
    if cur:
        out.append(cur)
    return out


def train_lora(
    rt: MLXModel,
    examples: list[tuple[list[int], int]],
    *,
    epochs: int,
    batch_size: int,
    base_lr: float,
    rng: random.Random,
    log: Log,
) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    model = rt.model
    model.train()
    opt = optim.Adam(learning_rate=base_lr, betas=[0.9, 0.95], eps=1e-8)

    def loss(m, inputs, targets, mask, n_tokens):
        out = m.language_model(inputs)
        logits = getattr(out, "logits", out)
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets) * mask
        return ce.sum() / n_tokens  # mean over the whole optimizer batch's supervised tokens

    grad_fn = nn.value_and_grad(model, loss)
    with differentiable_attention():
        for ep in range(1, epochs + 1):
            lr = base_lr * max(0.25, 1.0 - (ep - 1) / epochs)
            opt.learning_rate = lr
            order = list(range(len(examples)))
            rng.shuffle(order)
            t0, losses = time.time(), []
            for start in range(0, len(order), batch_size):
                batch = [examples[i] for i in order[start : start + batch_size]]
                n_tokens = mx.array(float(sum(len(ids) - cut for ids, cut in batch)))
                total, grads = 0.0, None
                for mb in micro_batches(batch, TOKEN_BUDGET):
                    inp, tgt, msk = collate(mb)
                    value, g = grad_fn(model, mx.array(inp), mx.array(tgt), mx.array(msk), n_tokens)
                    grads = g if grads is None else tree_map(mx.add, grads, g)
                    mx.eval(grads, value)
                    total += value.item()
                opt.update(model, grads)
                mx.eval(model.trainable_parameters(), opt.state)
                losses.append(total)
            log(
                f"epoch {ep}/{epochs}: {len(losses)} steps, lr {lr:.2e}, "
                f"loss {sum(losses) / len(losses):.4f} (last {losses[-1]:.4f}), {time.time() - t0:.0f}s"
            )
    model.eval()


def save_adapter(rt: MLXModel, out_dir: Path, meta: dict[str, Any]) -> Path:
    from . import lora

    recipe = meta["recipe"]
    lora.save(rt.model, out_dir, rank=recipe["rank"], alpha=recipe["alpha"])
    (out_dir / "kestrel_train.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir


# ---------------------------------------------------------------- scoring


def draft_checks(rec: dict[str, Any], draft: str) -> dict[str, Any]:
    g = gate(draft, rec["prompt"])
    v = g.violations
    return {
        "voice_score": g.score,
        "violations": v,
        "faithful": spark_faithful(rec["spark"], draft),
        "antithesis_free": not any(x.startswith("antithesis:") for x in v),
        "crutch_free": not any(x.startswith(("copywriter:", "ai_crutch:")) for x in v),
        "fact_grounded": not any(x.startswith("invented_") for x in v),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(rows), 1)

    def pct(key: str) -> float:
        return round(100.0 * sum(1 for r in rows if r[key]) / n, 1)

    return {
        "n": len(rows),
        "mean_p_human_v5_pct": round(100.0 * sum(r["p_human_v5"] for r in rows) / n, 1),
        "turing_pass_0.5_pct": round(100.0 * sum(1 for r in rows if r["p_human_v5"] >= 0.5) / n, 1),
        "voice_clean_v5_pct": round(100.0 * sum(1 for r in rows if r["voice_score"] == 1.0) / n, 1),
        "faithful_pct": pct("faithful"),
        "antithesis_free_pct": pct("antithesis_free"),
        "crutch_free_pct": pct("crutch_free"),
        "fact_grounded_pct": pct("fact_grounded"),
        "avg_chars": round(sum(len(r["draft"]) for r in rows) / n, 1),
    }


def evaluate(rt: MLXModel, recs: list[dict[str, Any]], detector, recipe: Recipe, log: Log) -> dict[str, Any]:
    rows = []
    t0 = time.time()
    for i, rec in enumerate(recs, 1):
        p = rt.chat_prompt(WRITER_V5_SYSTEM, rec["prompt"])
        draft = reply_text(rt.sample(p, 1, recipe.eval_temp)[0])
        rows.append(
            {
                "id": rec["id"],
                "spark": rec["spark"],
                "draft": draft,
                "target_tweet": rec["target_tweet"],
                **draft_checks(rec, draft),
            }
        )
        if i % 10 == 0:
            log(f"eval {i}/{len(recs)} ({time.time() - t0:.0f}s)")
    for r, ph in zip(rows, detector.p_human([r["draft"] for r in rows]), strict=True):
        r["p_human_v5"] = ph
    return {"summary": summarize(rows), "results": rows}


def logic_ok(rt: MLXModel, prompt: str, draft: str) -> bool:
    """The base model (adapter off) as the hard logic & faithfulness gate, as in train_writer_v5.py."""
    from .llm import extract_json

    u = f"Input:\n{prompt}\n\nDraft:\n{draft}\n\nReturn JSON."
    with rt.base_only():
        raw = rt.sample(rt.chat_prompt(LOGIC_CHECK_SYSTEM, u), 1, 0.0, max_tokens=640)[0]
    obj = extract_json(reply_text(raw)) or {}
    return obj.get("makes_sense") is True and obj.get("faithful") is True


def mine(rt: MLXModel, recs: list[dict[str, Any]], detector, recipe: Recipe, log: Log) -> tuple[list, dict]:
    stats = {
        "briefs_mined": len(recs),
        "total_drafts": 0,
        "clean_faithful_drafts": 0,
        "turing_passing_drafts": 0,
        "logic_rejected": 0,
        "winners_kept": 0,
    }
    winners = []
    t0 = time.time()
    for i, rec in enumerate(recs, 1):
        p = rt.chat_prompt(WRITER_V5_SYSTEM, rec["prompt"])
        seen, clean = set(), []
        for raw in rt.sample(p, recipe.mine_samples, recipe.mine_temp):
            stats["total_drafts"] += 1
            d = reply_text(raw)
            norm = " ".join(d.lower().split())
            if not d or norm in seen:
                continue
            if gate(d, rec["prompt"]).score == 1.0 and spark_faithful(rec["spark"], d):
                seen.add(norm)
                clean.append(d)
        stats["clean_faithful_drafts"] += len(clean)
        scored = sorted(
            (
                (ph, d)
                for ph, d in zip(detector.p_human(clean), clean, strict=True)
                if ph >= recipe.min_p_human
            ),
            reverse=True,
        )
        stats["turing_passing_drafts"] += len(scored)
        for ph, d in scored[:3]:
            if logic_ok(rt, rec["prompt"], d):
                winners.append(
                    {"id": rec["id"] + "_rest", "prompt": rec["prompt"], "target_tweet": d, "p_human": ph}
                )
                break
            stats["logic_rejected"] += 1
        if i % 10 == 0:
            log(f"mine {i}/{len(recs)}: {len(winners)} winners ({time.time() - t0:.0f}s)")
    stats["winners_kept"] = len(winners)
    stats["mean_winner_p_human"] = round(sum(w["p_human"] for w in winners) / max(len(winners), 1), 3)
    return winners, stats


# ---------------------------------------------------------------- stages


class Run:
    """Files for one local training run under `<data dir>/train/`; the final adapter goes to settings."""

    def __init__(self, settings, recipe: Recipe | None = None, limit: int | None = None):
        self.settings = settings
        self.recipe = recipe or Recipe()
        self.limit = limit
        self.dir = settings.data_dir / "train"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sft_dir = self.dir / "sft-ep03"
        self.winners_path = self.dir / "rest_winners.json"
        self.final_dir = settings.train_out
        self._detector = None

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with (self.dir / "train.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def data(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        train, ev = fetch_data(self.dir / "data")
        if self.limit:
            train, ev = train[: self.limit], ev[: max(4, self.limit // 4)]
        return train, ev

    @property
    def detector(self):
        if self._detector is None:
            from .detector import Detector

            self._detector = Detector()
        return self._detector

    def model(self, adapter: Path | None = None) -> MLXModel:
        self.log(f"loading {self.settings.writer_base_model}" + (f" + {adapter}" if adapter else ""))
        t0 = time.time()
        rt = MLXModel(self.settings.writer_base_model, adapter).load()
        self.log(f"loaded in {time.time() - t0:.0f}s")
        return rt

    def _train(self, rt: MLXModel, rows: list[dict[str, Any]], epochs: int, batch: int, lr: float) -> None:
        counts = attach_lora(rt.model, self.recipe)
        parts = ", ".join(f"{k} {v / 1e6:.1f}M" for k, v in counts.items())
        self.log(
            f"LoRA rank {self.recipe.rank}: {sum(counts.values()) / 1e6:.1f}M trainable parameters ({parts})"
        )
        examples = [encode_example(rt, r["prompt"], r["target_tweet"]) for r in rows]
        lens = sorted(len(ids) for ids, _ in examples)
        self.log(f"{len(examples)} examples, tokens median {lens[len(lens) // 2]}, max {lens[-1]}")
        train_lora(
            rt, examples, epochs=epochs, batch_size=batch, base_lr=lr, rng=random.Random(SEED), log=self.log
        )

    def _eval(self, rt: MLXModel, ev: list[dict[str, Any]], label: str) -> dict[str, Any]:
        res = evaluate(rt, ev, self.detector, self.recipe, self.log)
        res["published"] = PUBLISHED
        (self.dir / f"eval-{label}.json").write_text(
            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.log(f"eval {label}: {json.dumps(res['summary'])}")
        return res["summary"]

    def sft(self) -> dict[str, Any]:
        train, ev = self.data()
        rt = self.model()
        r = self.recipe
        self._train(rt, train, r.sft_epochs, r.sft_batch, r.sft_lr)
        save_adapter(rt, self.sft_dir, {"stage": "sft", "recipe": vars(r), "train_n": len(train)})
        self.log(f"saved {self.sft_dir}")
        return self._eval(rt, ev, "sft")

    def mine(self) -> dict[str, Any]:
        train, _ = self.data()
        rt = self.model(self.sft_dir)
        pool = list(train)
        random.Random(SEED).shuffle(pool)
        winners, stats = mine(rt, pool[: self.recipe.mine_n], self.detector, self.recipe, self.log)
        self.winners_path.write_text(
            json.dumps({"stats": stats, "winners": winners}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.log(f"mined: {json.dumps(stats)}")
        return stats

    def joint(self) -> dict[str, Any]:
        train, ev = self.data()
        winners = json.loads(self.winners_path.read_text(encoding="utf-8"))["winners"]
        if len(winners) < 20 and not self.limit:
            raise RuntimeError(f"too few ReST winners ({len(winners)}); the original refuses below 20")
        rows = train + winners + winners  # winners upweighted 2x, as in polish_writer_v5_rest.py
        rt = self.model()
        r = self.recipe
        self._train(rt, rows, r.joint_epochs, r.joint_batch, r.joint_lr)
        save_adapter(
            rt,
            self.final_dir,
            {"stage": "rest-final", "recipe": vars(r), "train_n": len(train), "winners": len(winners)},
        )
        self.log(f"saved {self.final_dir}")
        return self._eval(rt, ev, "final")

    def evaluate(self, adapter: Path | None) -> dict[str, Any]:
        _, ev = self.data()
        rt = self.model(adapter)
        return self._eval(rt, ev, adapter.name if adapter else "base")


def free_memory() -> None:
    import gc

    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
