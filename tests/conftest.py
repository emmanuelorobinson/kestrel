from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from kestrel.config import Settings, load_settings
from kestrel.pipeline import Engine
from kestrel.store import Store


class FakeWriter:
    name = "fake"

    def __init__(self, drafts: list[str]):
        self.drafts = drafts
        self.prompts: list[str] = []

    async def write(self, prompt: str, n: int, temperature: float) -> list[str]:
        self.prompts.append(prompt)
        return self.drafts[:n]


class FakeDetector:
    def p_human(self, texts: list[str]) -> list[float]:
        # Longer drafts look "more human" here, just to make ranking observable.
        return [round(min(len(t) / 200, 0.99), 4) for t in texts]


class FakeLLM:
    model = "fake-llm"

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    async def chat_json(self, messages, **_kw):
        self.calls.append(messages)
        return self.replies.pop(0)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch) -> Settings:
    for k in (
        "TINKER_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "KESTREL_LLM_API_KEY",
        "KESTREL_LLM_BASE_URL",
        "KESTREL_WRITER_ADAPTER",
        "KESTREL_TOKEN",
        "KESTREL_ALLOWED_HOSTS",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KESTREL_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KESTREL_DETECTOR", "off")
    s = load_settings()
    # Never pick up the adapter bundled in model/.
    return replace(
        s,
        tinker_api_key=None,
        llm_api_key=None,
        llm_enabled=False,
        token=None,
        writer_adapter=tmp_path / "model",
    )


@pytest.fixture
def make_engine(settings: Settings):
    def _make(drafts=None, llm=None, detector=True) -> Engine:
        return Engine(
            settings=settings,
            store=Store(settings.db_path),
            llm=llm,
            writer=FakeWriter(drafts or []) if drafts is not None else None,
            detector=FakeDetector() if detector else None,
        )

    return _make
