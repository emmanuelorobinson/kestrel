"""Run Inkling-2-Mini (plus a writer LoRA) on this Mac with MLX.

mlx-vlm loads the native `thinkingmachines/Inkling-2-Mini` checkpoint (packed NVFP4/MXFP8 experts,
~20 GB). Prompts go through the model's own chat template with `reasoning_effort="none"`, which renders
token-for-token what tinker-cookbook's `tml_v0` renderer built with `effort=0.0` for the v5 training run.
"""

from __future__ import annotations

import asyncio
import re
import threading
from contextlib import contextmanager
from pathlib import Path

from .config import adapter_ready
from .writer import WRITER_V5_SYSTEM

__all__ = ["MLXModel", "MLXWriter", "adapter_ready", "mlx_available", "reply_text"]

MAX_TOKENS = 240
_TEXT_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", re.S
)
_SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")


def mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_vlm  # noqa: F401
    except ImportError:
        return False
    return True


def reply_text(raw: str) -> str:
    """The model turn's text: the last `content_text` part, without control tokens or thinking."""
    parts = _TEXT_RE.findall(raw)
    text = parts[-1] if parts else raw
    return _SPECIAL_RE.sub("", text).strip()


class MLXModel:
    """One loaded base model, optionally with a LoRA. Calls are serialised; MLX runs one graph at a time."""

    def __init__(self, base_model: str, adapter: Path | None = None):
        self.base_model = base_model
        self.adapter = adapter
        self.model = None
        self.processor = None
        self.lock = threading.RLock()

    @property
    def tokenizer(self):
        self.load()
        return getattr(self.processor, "tokenizer", self.processor)

    def load(self) -> MLXModel:
        with self.lock:
            if self.model is None:
                from mlx_vlm import load

                self.model, self.processor = load(self.base_model)
                if self.adapter is not None:
                    from . import lora

                    if lora.is_tinker_layout(self.adapter):
                        lora.load(self.model, self.adapter)
                    else:  # an adapter saved by mlx-vlm (the first local run)
                        from mlx_vlm.trainer.peft import load_adapters

                        load_adapters(self.model, self.adapter)
                self.model.eval()
        return self

    def chat_prompt(self, system: str, user: str, assistant: str | None = None) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if assistant is not None:
            msgs.append({"role": "assistant", "content": assistant})
        return self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=assistant is None, reasoning_effort="none"
        )

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def sample(self, prompt: str, n: int, temperature: float, max_tokens: int = MAX_TOKENS) -> list[str]:
        """n independent completions of an already templated prompt, as raw decoded text.

        Plain temperature sampling (no top-p/top-k), as Tinker's sampler does; 0 is greedy.
        """
        import mlx.core as mx
        from mlx_vlm.generate import generate_step

        self.load()
        tok = self.tokenizer
        # End of the model's whole turn. Not <|end_message|>: the base model may close a thinking
        # message first and only then write its text.
        stop = {tok.convert_tokens_to_ids("<|content_model_end_sampling|>")}
        stop.add(tok.eos_token_id)
        prompt_ids = mx.array([self.encode(prompt)])
        out = []
        with self.lock:
            for _ in range(n):
                toks: list[int] = []
                steps = generate_step(
                    prompt_ids, self.model, None, None, max_tokens=max_tokens, temperature=temperature
                )
                for token, _ in steps:
                    t = int(token)
                    toks.append(t)
                    if t in stop:
                        break
                out.append(tok.decode(toks, skip_special_tokens=False))
        return out

    @contextmanager
    def base_only(self):
        """Temporarily switch every LoRA layer off (scale 0), e.g. to use the base model as a judge."""
        saved = []
        for _, m in self.model.named_modules():
            if hasattr(m, "lora_a") and hasattr(m, "scale"):
                saved.append((m, m.scale))
                m.scale = 0.0
        try:
            yield
        finally:
            for m, s in saved:
                m.scale = s


class MLXWriter:
    """Inkling-2-Mini with the v5 writer LoRA re-trained by `kestrel train` (the bundled one, or your own)."""

    # The first call loads ~20 GB of weights; drafts are then sampled one after another.
    timeout_s = 600.0

    def __init__(self, base_model: str, adapter: Path):
        self.rt = MLXModel(base_model, adapter)
        from .config import BUNDLED_ADAPTER

        label = "bundled" if adapter.resolve() == BUNDLED_ADAPTER.resolve() else str(adapter)
        self.name = f"inkling-2-mini-tweet-v5-local ({label})"

    def write_sync(self, prompt: str, n: int, temperature: float) -> list[str]:
        p = self.rt.chat_prompt(WRITER_V5_SYSTEM, prompt)
        return [t for t in (reply_text(r) for r in self.rt.sample(p, n, temperature)) if t]

    async def write(self, prompt: str, n: int, temperature: float) -> list[str]:
        return await asyncio.to_thread(self.write_sync, prompt, n, temperature)
