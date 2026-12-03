from pathlib import Path

from kestrel import mlx_writer, writer
from kestrel.mlx_writer import adapter_ready, reply_text
from kestrel.train import collate, summarize


def test_reply_text_takes_the_model_turn_text():
    raw = "<|message_model|><|content_text|>shipped it, finally<|end_message|><|content_model_end_sampling|>"
    assert reply_text(raw) == "shipped it, finally"
    # thinking (if any) comes before the text part; only the last text part is the reply
    raw = "<|message_model|><|content_thinking|>hmm<|end_message|><|message_model|><|content_text|>ok then<|end_message|>"
    assert reply_text(raw) == "ok then"
    assert reply_text("no markers at all") == "no markers at all"


def test_collate_masks_only_the_model_turn():
    # ids: 3 prompt tokens, then a 2-token reply; and a shorter example that gets padded
    inp, tgt, msk = collate([([1, 2, 3, 10, 11], 3), ([1, 2, 20], 2)])
    assert inp == [[1, 2, 3, 10], [1, 2, 0, 0]]
    assert tgt == [[2, 3, 10, 11], [2, 20, 0, 0]]
    assert msk == [[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]]


def test_adapter_ready(tmp_path: Path):
    assert not adapter_ready(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    assert not adapter_ready(tmp_path)
    # A clone without Git LFS leaves a ~130-byte pointer file in place of the weights.
    (tmp_path / "adapters.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
    assert not adapter_ready(tmp_path)
    (tmp_path / "adapters.safetensors").write_bytes(b"\0" * 4096)
    assert adapter_ready(tmp_path)


def test_auto_prefers_a_local_adapter(settings, monkeypatch):
    monkeypatch.setattr(mlx_writer, "mlx_available", lambda: True)
    assert writer.pick_writer(settings, None) is None  # no adapter, no keys
    settings.writer_adapter.mkdir(parents=True)
    (settings.writer_adapter / "adapter_config.json").write_text("{}")
    (settings.writer_adapter / "adapters.safetensors").write_bytes(b"\0" * 4096)
    w = writer.pick_writer(settings, None)
    assert isinstance(w, mlx_writer.MLXWriter)
    assert "local" in w.name


def test_summarize_matches_the_published_metric_names():
    rows = [
        {
            "draft": "a" * 40,
            "p_human_v5": 0.6,
            "voice_score": 1.0,
            "faithful": True,
            "antithesis_free": True,
            "crutch_free": True,
            "fact_grounded": True,
        },
        {
            "draft": "b" * 60,
            "p_human_v5": 0.2,
            "voice_score": 0.5,
            "faithful": False,
            "antithesis_free": True,
            "crutch_free": False,
            "fact_grounded": True,
        },
    ]
    s = summarize(rows)
    assert s["mean_p_human_v5_pct"] == 40.0
    assert s["turing_pass_0.5_pct"] == 50.0
    assert s["voice_clean_v5_pct"] == 50.0
    assert s["crutch_free_pct"] == 50.0
    assert s["avg_chars"] == 50.0


def test_micro_batches_respect_the_token_budget():
    from kestrel.train import micro_batches

    batch = [([0] * n, 1) for n in (100, 210, 50, 200, 400, 120)]
    parts = micro_batches(batch, budget=420)
    assert sorted(len(ids) for mb in parts for ids, _ in mb) == sorted(len(ids) for ids, _ in batch)
    for mb in parts:
        assert len(mb) * max(len(ids) for ids, _ in mb) <= 420 or len(mb) == 1


def test_chat_prompt_loads_model_first(monkeypatch):
    """The writer builds its prompt before sampling, so the tokenizer must load the model itself."""
    from kestrel.mlx_writer import MLXModel

    class Tok:
        def apply_chat_template(self, msgs, **kw):
            return "|".join(m["content"] for m in msgs)

    rt = MLXModel("base")

    def fake_load():
        rt.processor = Tok()
        return rt

    monkeypatch.setattr(rt, "load", fake_load)
    assert rt.chat_prompt("sys", "hi") == "sys|hi"
