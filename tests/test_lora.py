"""Tinker-layout LoRA on a tiny routed-expert block (no model download)."""

import pytest

mx = pytest.importorskip("mlx.core")
switch_layers = pytest.importorskip("mlx_vlm.models.switch_layers")

from kestrel.lora import LoRASwitchGLU  # noqa: E402


def _block():
    mx.random.seed(0)
    base = switch_layers.SwitchGLU(16, 8, 4)
    base.freeze()
    return base


@pytest.mark.parametrize("tokens", [3, 20])  # unsorted and sorted (indices.size >= 64) gather paths
def test_fresh_adapter_is_identity_and_shared_outer(tokens):
    base = _block()
    x = mx.random.normal((1, tokens, 16))
    idx = mx.random.randint(0, 4, (1, tokens, 4))
    want = base(x, idx)
    lo = LoRASwitchGLU(base, r=2, scale=1.0)
    assert mx.allclose(lo(x, idx), want).item()
    # gate/up: A shared on the hidden side, B per expert; down: A per expert, B shared on the hidden side.
    assert lo.lora_up.lora_a.shape == (2, 16) and lo.lora_up.lora_b.shape == (4, 8, 2)
    assert lo.lora_down.lora_a.shape == (4, 2, 8) and lo.lora_down.lora_b.shape == (16, 2)
    lo.lora_down.lora_b = mx.ones((16, 2))
    assert not mx.allclose(lo(x, idx), want).item()


def test_expert_adapter_matches_dense_reference():
    base = _block()
    lo = LoRASwitchGLU(base, r=2, scale=0.5)
    lo.lora_up.lora_b = mx.random.normal((4, 8, 2))
    x = mx.random.normal((1, 1, 16))
    idx = mx.array([[[2]]])
    got = lo(x, idx)[0, 0, 0]
    w_up = base.up_proj.weight[2] + 0.5 * lo.lora_up.lora_b[2] @ lo.lora_up.lora_a
    up = x[0, 0] @ w_up.T
    gate = x[0, 0] @ base.gate_proj.weight[2].T
    want = base.activation(up, gate) @ base.down_proj.weight[2].T
    assert mx.allclose(got, want, atol=1e-4).item()
