import httpx
import pytest

from kestrel import config
from kestrel.config import load_settings
from kestrel.llm import ChatLLM


def _adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}")
    (path / "adapters.safetensors").write_bytes(b"\0" * 4096)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in (
        "KESTREL_WRITER_ADAPTER",
        "OPENROUTER_API_KEY",
        "OPENROUTER_BASE_URL",
        "KESTREL_LLM_API_KEY",
        "KESTREL_LLM_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KESTREL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "BUNDLED_ADAPTER", tmp_path / "model")
    return monkeypatch


def test_adapter_bundled_by_default(env, tmp_path):
    s = load_settings()
    assert s.writer_adapter == tmp_path / "model"
    assert s.train_out == tmp_path / "data" / "writer-v5-local"


def test_own_training_wins_over_bundled(env, tmp_path):
    _adapter(tmp_path / "data" / "writer-v5-local")
    assert load_settings().writer_adapter == tmp_path / "data" / "writer-v5-local"


def test_explicit_adapter_wins(env, tmp_path):
    _adapter(tmp_path / "data" / "writer-v5-local")
    env.setenv("KESTREL_WRITER_ADAPTER", str(tmp_path / "mine"))
    assert load_settings().writer_adapter == tmp_path / "mine"


def test_llm_off_without_key_or_url(env):
    assert load_settings().llm_enabled is False


def test_local_llm_needs_no_key(env):
    env.setenv("KESTREL_LLM_BASE_URL", "http://127.0.0.1:11434/v1/")
    s = load_settings()
    assert s.llm_enabled and s.llm_api_key is None and s.llm_base_url == "http://127.0.0.1:11434/v1"


def test_openrouter_key_still_works(env):
    env.setenv("OPENROUTER_API_KEY", "k")
    s = load_settings()
    assert s.llm_enabled and s.llm_api_key == "k" and s.llm_base_url == config.OPENROUTER_URL


async def test_json_mode_falls_back_when_rejected():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.read().decode()
        seen.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": 'ok {"a": 1}'}}]})

    llm = ChatLLM(None, "local-model", "http://local.test/v1")
    llm._client = httpx.AsyncClient(base_url="http://local.test/v1", transport=httpx.MockTransport(handler))
    assert await llm.chat_json([{"role": "user", "content": "hi"}]) == {"a": 1}
    assert await llm.chat_json([{"role": "user", "content": "hi"}]) == {"a": 1}
    assert seen == [True, False, False]
    await llm.aclose()
