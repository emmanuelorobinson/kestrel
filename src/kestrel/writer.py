"""Turn a spark into tweet drafts.

The primary writer is Inkling-2-Mini with the tweet writer v5 LoRA: the local re-train on Apple Silicon
(`mlx_writer.py`), or the published original on Tinker. Both are prompted exactly as v5 was trained (system
prompt and `Spark:` / `Quote-tweeting:` user formats from `train_writer_v5.py` and `writer_eval_v5.jsonl`).
Without either, a general chat model (OpenRouter or a local server) stands in with the same system prompt;
its drafts are labelled so they are never mistaken for the v5 model's.
"""

from __future__ import annotations

import asyncio
from typing import Literal, Protocol

from .config import Settings
from .llm import ChatLLM

Kind = Literal["original", "reply", "quote"]

WRITER_V5_SYSTEM = (
    "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
    "Keep it sharp, direct, and natural — never like a marketer, AI assistant, or LinkedIn post. "
    "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
)


def build_prompt(kind: Kind, spark: str, target_text: str | None = None) -> str:
    """The user message the v5 writer saw in training.

    v5 was trained on originals and quotes only. A reply is framed as a quote of the post being
    answered: the closest format it knows, and the target's text then counts as grounding.
    """
    spark = " ".join(spark.split())
    if kind in ("quote", "reply") and target_text:
        return f'Quote-tweeting:\n"{target_text.strip()}"\n\nSpark: {spark}'
    return f"Spark: {spark}"


class Writer(Protocol):
    name: str

    async def write(self, prompt: str, n: int, temperature: float) -> list[str]: ...


class TinkerWriter:
    """Samples the v5 LoRA (`tinker://.../unbiased_writer_v5-rest-final`)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.name = f"inkling-2-mini-tweet-v5 ({settings.writer_checkpoint.rsplit('/', 1)[-1]})"
        self._sampler = None
        self._renderer = None
        self._init_lock = asyncio.Lock()

    async def _ensure(self) -> None:
        async with self._init_lock:
            if self._sampler is not None:
                return
            import os

            import tinker
            from tinker_cookbook import model_info, renderers
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            os.environ.setdefault("TINKER_API_KEY", self.settings.tinker_api_key or "")
            fam = self.settings.writer_base_model
            tok = get_tokenizer(fam)
            name = model_info.get_recommended_renderer_names(fam)[0]
            self._renderer = renderers.get_renderer(name, tok, model_name=fam)
            svc = tinker.ServiceClient()
            self._sampler = await svc.create_sampling_client_async(model_path=self.settings.writer_checkpoint)
            self._tinker = tinker
            self._renderers = renderers

    async def write(self, prompt: str, n: int, temperature: float) -> list[str]:
        await self._ensure()
        r = self._renderer
        model_input = r.build_generation_prompt(
            [{"role": "system", "content": WRITER_V5_SYSTEM}, {"role": "user", "content": prompt}], effort=0.0
        )
        resp = await self._sampler.sample_async(
            prompt=model_input,
            num_samples=n,
            sampling_params=self._tinker.SamplingParams(
                max_tokens=240, temperature=temperature, stop=r.get_stop_sequences()
            ),
        )
        out = []
        for seq in resp.sequences:
            parsed, _ = r.parse_response(seq.tokens)
            out.append(self._renderers.get_text_content(parsed).strip())
        return out


class LLMWriter:
    """Fallback: a general chat model with the v5 system prompt. Lower quality; labelled as such."""

    def __init__(self, llm: ChatLLM):
        self.llm = llm
        self.name = f"fallback:{llm.model}"

    async def write(self, prompt: str, n: int, temperature: float) -> list[str]:
        msgs = [{"role": "system", "content": WRITER_V5_SYSTEM}, {"role": "user", "content": prompt}]
        results = await asyncio.gather(
            *[self.llm.chat(msgs, temperature=temperature, max_tokens=300) for _ in range(n)],
            return_exceptions=True,
        )
        texts = [r.strip().strip('"') for r in results if isinstance(r, str) and r.strip()]
        if not texts:
            errors = [r for r in results if isinstance(r, BaseException)]
            raise RuntimeError(f"LLM writer returned nothing: {errors[:1]}")
        return texts


OpenRouterWriter = LLMWriter  # the old name


def pick_writer(settings: Settings, llm: ChatLLM | None) -> Writer | None:
    """auto: the local LoRA (bundled or your own) on Apple Silicon, then the published v5 on Tinker, then the
    general LLM."""
    from .mlx_writer import MLXWriter, adapter_ready, mlx_available

    want = settings.writer_backend
    local_ok = mlx_available() and adapter_ready(settings.writer_adapter)
    tinker_ok = bool(settings.tinker_api_key)
    if tinker_ok:
        try:
            import tinker  # noqa: F401
            import tinker_cookbook  # noqa: F401
        except ImportError:
            tinker_ok = False
    if want == "local":
        return MLXWriter(settings.writer_base_model, settings.writer_adapter) if local_ok else None
    if want == "tinker":
        return TinkerWriter(settings) if tinker_ok else None
    if want in ("llm", "openrouter"):
        return LLMWriter(llm) if llm else None
    if local_ok:
        return MLXWriter(settings.writer_base_model, settings.writer_adapter)
    if tinker_ok:
        return TinkerWriter(settings)
    return LLMWriter(llm) if llm else None
