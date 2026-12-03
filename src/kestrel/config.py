"""Settings from the environment (and `.env` next to the project or in the data directory)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The writer LoRA shipped with the repository (Git LFS): run 2 of `kestrel train all`, see model/README.md.
BUNDLED_ADAPTER = PROJECT_ROOT / "model"

DEFAULT_PORT = 4101
OPENROUTER_URL = "https://openrouter.ai/api/v1"

# The published v5 writer checkpoint ("publicly accessible on Tinker", per the model card).
WRITER_V5_CHECKPOINT = (
    "tinker://480f3ca7-0631-533b-9ae8-adc357c500ed:train:0/sampler_weights/unbiased_writer_v5-rest-final"
)
WRITER_BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
DETECTOR_REPO = "poseljacob/Inkling-2-Mini-tweet-v5"


def adapter_ready(path: Path) -> bool:
    """A LoRA folder with its config and weights (and not a Git LFS pointer left by a clone without LFS)."""
    weights = [path / f for f in ("adapters.safetensors", "weights.safetensors")]
    return (path / "adapter_config.json").is_file() and any(
        w.is_file() and w.stat().st_size > 1024 for w in weights
    )


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    tinker_api_key: str | None
    writer_checkpoint: str
    writer_base_model: str
    writer_backend: str  # "auto" | "local" | "tinker" | "llm" ("openrouter" is the old name)
    writer_adapter: Path  # the LoRA the local writer uses (see resolve_adapter)
    train_out: Path  # where `kestrel train` saves the final LoRA
    # Any OpenAI-compatible chat endpoint: OpenRouter by default, or a local server (Ollama, LM Studio,
    # llama.cpp, vLLM) through KESTREL_LLM_BASE_URL. Writes sparks for `suggest`, judges drafts, and is
    # the fallback writer.
    llm_api_key: str | None
    llm_model: str
    llm_base_url: str
    llm_enabled: bool
    detector: str  # "auto" | "on" | "off"
    host: str
    port: int
    token: str | None
    allowed_hosts: list[str]

    @property
    def db_path(self) -> Path:
        return self.data_dir / "kestrel.db"

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "profile.md"

    @property
    def browser_profile_dir(self) -> Path:
        return self.data_dir / "chromium-profile"


def resolve_adapter(explicit: str | None, trained: Path) -> Path:
    """KESTREL_WRITER_ADAPTER if set; else your own `kestrel train` output if it exists; else the bundled one."""
    if explicit:
        return Path(explicit).expanduser()
    return trained if adapter_ready(trained) else BUNDLED_ADAPTER


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    data_dir = Path(os.environ.get("KESTREL_DATA_DIR") or Path.home() / ".kestrel").expanduser()
    load_dotenv(data_dir / ".env", override=False)
    data_dir.mkdir(parents=True, exist_ok=True)
    trained = data_dir / "writer-v5-local"
    env = os.environ.get
    llm_key = env("KESTREL_LLM_API_KEY") or env("OPENROUTER_API_KEY") or None
    llm_url = env("KESTREL_LLM_BASE_URL") or env("OPENROUTER_BASE_URL") or ""
    hosts = [h.strip() for h in os.environ.get("KESTREL_ALLOWED_HOSTS", "").split(",") if h.strip()]
    return Settings(
        data_dir=data_dir,
        tinker_api_key=os.environ.get("TINKER_API_KEY") or None,
        writer_checkpoint=os.environ.get("KESTREL_WRITER_CHECKPOINT") or WRITER_V5_CHECKPOINT,
        writer_base_model=os.environ.get("KESTREL_WRITER_BASE_MODEL") or WRITER_BASE_MODEL,
        writer_backend=(os.environ.get("KESTREL_WRITER") or "auto").lower(),
        writer_adapter=resolve_adapter(env("KESTREL_WRITER_ADAPTER"), trained),
        train_out=trained,
        llm_api_key=llm_key,
        llm_model=env("KESTREL_LLM_MODEL") or "deepseek/deepseek-v4.1-flash",
        llm_base_url=(llm_url or OPENROUTER_URL).rstrip("/"),
        # OpenRouter needs a key; a local server named by its URL usually does not.
        llm_enabled=bool(llm_key) or bool(llm_url),
        detector=(os.environ.get("KESTREL_DETECTOR") or "auto").lower(),
        host=os.environ.get("KESTREL_HOST") or "127.0.0.1",
        port=int(os.environ.get("KESTREL_PORT") or DEFAULT_PORT),
        token=os.environ.get("KESTREL_TOKEN") or None,
        allowed_hosts=hosts,
    )
