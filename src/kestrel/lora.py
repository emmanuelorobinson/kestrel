"""Tinker's LoRA layout for Inkling-2-Mini, in MLX.

Tinker's `create_lora_training_client` (train_mlp, train_attn and train_unembed all on by default, as the v5 run
used them) adapts, per rank (tinker_cookbook.hyperparam_utils, "thinkingmachines/Inkling-2-Mini"):

  attn     611,328  q, k, v, o, the attention gate and r_proj of all 24 layers
  unembed  203,328  the LM head (2304 -> 201,024)
  mlp   10,782,720  gate, up and down of the 128 routed experts in all 24 layers, "shared-outer": the LoRA
                    factor on the model's hidden dimension is shared by all experts, the factor on the expert's
                    own dimension is per expert

which is 371.1M trainable parameters at rank 32. `attach` builds exactly that (the counts are checked in tests).
Scale is alpha / rank. One factor of each pair starts at zero, so a fresh adapter leaves the model unchanged.
Every LoRA module carries `lora_a`, `lora_b` and `scale`, so `MLXModel.base_only` can switch them off.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

LAYOUT = "tinker"
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj")
# Per-rank counts Tinker reports for Inkling-2-Mini.
TINKER_PER_RANK = {"attn": 611_328, "unembed": 203_328, "mlp": 10_782_720}


def _uniform(shape: tuple[int, ...], fan_in: int) -> mx.array:
    bound = 1 / math.sqrt(fan_in)
    return mx.random.uniform(low=-bound, high=bound, shape=shape)


class LoRALinear(nn.Module):
    """y = W x + scale * B A x for a dense or quantized linear layer."""

    def __init__(self, linear: nn.Module, r: int, scale: float):
        super().__init__()
        out_dims, in_dims = linear.weight.shape
        if isinstance(linear, nn.QuantizedLinear):
            in_dims = in_dims * 32 // linear.bits
        self.linear = linear
        self.scale = scale
        self.lora_a = _uniform((r, in_dims), in_dims)
        self.lora_b = mx.zeros((out_dims, r))

    def delta(self, x: mx.array) -> mx.array:
        # Factors are stored in FP32 (Adam state too) and applied in the activation's dtype.
        a, b = self.lora_a.astype(x.dtype), self.lora_b.astype(x.dtype)
        return ((x @ a.T) @ b.T) * self.scale

    def __call__(self, x: mx.array) -> mx.array:
        y = self.linear(x)
        return y + self.delta(x).astype(y.dtype)


class LoRAHead(LoRALinear):
    """The LM head. Inkling computes logits in FP32 from BF16 weights; at inference the FP32 copy is cached
    (the base model's own fast path does the same) instead of being converted on every decode step."""

    def __call__(self, x: mx.array) -> mx.array:
        w = self.linear.weight
        if self.training or not isinstance(self.linear, nn.Linear) or x.dtype != mx.float32:
            y = self.linear(x)
        else:
            cached = self.__dict__.get("_w32")
            if cached is None or cached[0] is not w:
                cached = (w, w.astype(mx.float32))
                object.__setattr__(self, "_w32", cached)
            y = x @ cached[1].T
        return y + self.delta(x).astype(y.dtype)


class _ExpertLoRA(nn.Module):
    """LoRA for one switch projection (in -> out per expert), shared-outer.

    shared_in=True  (gate, up: hidden -> expert):  A (r, in) shared, B (E, out, r) per expert.
    shared_in=False (down: expert -> hidden):      A (E, r, in) per expert, B (out, r) shared.
    """

    def __init__(self, experts: int, in_dims: int, out_dims: int, r: int, scale: float, shared_in: bool):
        super().__init__()
        self.scale = scale
        self.shared_in = shared_in
        if shared_in:
            self.lora_a = _uniform((r, in_dims), in_dims)
            self.lora_b = mx.zeros((experts, out_dims, r))
        else:
            self.lora_a = _uniform((experts, r, in_dims), in_dims)
            self.lora_b = mx.zeros((out_dims, r))

    def __call__(self, x: mx.array, idx: mx.array, sorted_indices: bool) -> mx.array:
        a, b = self.lora_a.astype(x.dtype), self.lora_b.astype(x.dtype)
        if self.shared_in:
            z = x @ a.T
            z = mx.gather_mm(z, b.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices)
        else:
            z = mx.gather_mm(x, a.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=sorted_indices)
            z = z @ b.T
        return z * self.scale


class LoRASwitchGLU(nn.Module):
    """A SwitchGLU (routed experts) with shared-outer LoRA on gate, up and down.

    Keeps the base projections under their own names (other code reads `down_proj.mode`), and always runs the
    plain gather path: mlx-vlm's fused decode kernels read the quantized weights directly and would skip the
    adapter, and they only engage for `type(mlp) is SwitchGLU`, which this is not.
    """

    def __init__(self, base: nn.Module, r: int, scale: float):
        super().__init__()
        self.gate_proj = base.gate_proj
        self.up_proj = base.up_proj
        self.down_proj = base.down_proj
        self.activation = base.activation
        self.num_experts = base.num_experts
        hidden, inter, e = base.up_proj.input_dims, base.up_proj.output_dims, base.num_experts
        self.lora_gate = _ExpertLoRA(e, hidden, inter, r, scale, shared_in=True)
        self.lora_up = _ExpertLoRA(e, hidden, inter, r, scale, shared_in=True)
        self.lora_down = _ExpertLoRA(e, inter, hidden, r, scale, shared_in=False)

    def masked(self, x: mx.array, indices: mx.array) -> mx.array:
        out = self(x, mx.maximum(indices, 0))
        return mx.where((indices >= 0)[..., None], out, 0)

    def __call__(self, x, indices, weights=None, shared=None, residual=None):
        from mlx_vlm.models.switch_layers import SwitchGLU, _gather_sort, _scatter_unsort

        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        if self.training:
            idx = mx.stop_gradient(idx)
        s = do_sort
        up = self.up_proj(x, idx, sorted_indices=s)
        up = up + self.lora_up(x, idx, s).astype(up.dtype)
        gate = self.gate_proj(x, idx, sorted_indices=s)
        gate = gate + self.lora_gate(x, idx, s).astype(gate.dtype)
        h = self.activation(up, gate)
        out = self.down_proj(h, idx, sorted_indices=s)
        out = out + self.lora_down(h, idx, s).astype(out.dtype)
        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        return SwitchGLU._combine(out.squeeze(-2), weights, shared, residual)


def _set(parent: nn.Module, name: str, module: nn.Module) -> None:
    if isinstance(parent, list):
        parent[int(name)] = module
    else:
        setattr(parent, name, module)


def attach(model: nn.Module, rank: int, alpha: float) -> dict[str, int]:
    """Freeze the model and add Tinker-layout LoRA to its language model. Returns trainable counts by part."""
    from mlx_vlm.models.switch_layers import SwitchGLU

    scale = alpha / rank
    lm = model.language_model
    model.freeze()
    counts = {"attn": 0, "unembed": 0, "mlp": 0}
    targets: list[tuple[nn.Module, str, nn.Module, str]] = []
    for path, mod in lm.named_modules():
        parts = path.split(".")
        if (
            isinstance(mod, (nn.Linear, nn.QuantizedLinear))
            and "self_attn" in parts
            and parts[-1] in ATTN_TARGETS
        ):
            targets.append((lm, path, LoRALinear(mod, rank, scale), "attn"))
        elif type(mod) is SwitchGLU:
            targets.append((lm, path, LoRASwitchGLU(mod, rank, scale), "mlp"))
    targets.append((lm, "lm_head", LoRAHead(lm.lm_head, rank, scale), "unembed"))
    for root, path, new, part in targets:
        *parents, leaf = path.split(".")
        parent = root
        for p in parents:
            parent = parent[int(p)] if isinstance(parent, list) else getattr(parent, p)
        _set(parent, leaf, new)
        counts[part] += sum(
            v.size for k, v in _flat(new.parameters()) if k.split(".")[-1] in ("lora_a", "lora_b")
        )
    return counts


def _flat(tree: Any) -> list[tuple[str, mx.array]]:
    from mlx.utils import tree_flatten

    return tree_flatten(tree)


def save(model: nn.Module, out_dir: Path, rank: int, alpha: float) -> None:
    """Saves the factors in BF16, the dtype they are applied in (FP32 only adds file size: same greedy
    output, logits within 1e-3, on the run-2 adapter)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.astype(mx.bfloat16) for k, v in _flat(model.trainable_parameters())}
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), weights)
    cfg = {"kestrel_layout": LAYOUT, "rank": rank, "alpha": alpha}
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def is_tinker_layout(adapter: Path) -> bool:
    try:
        cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return cfg.get("kestrel_layout") == LAYOUT


def load(model: nn.Module, adapter: Path) -> None:
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    attach(model, int(cfg["rank"]), float(cfg["alpha"]))
    weights = mx.load(str(adapter / "adapters.safetensors"))
    model.load_weights(list(weights.items()), strict=False)
    missing = {k for k, _ in _flat(model.trainable_parameters())} - set(weights)
    if missing:
        raise ValueError(f"adapter {adapter} lacks {len(missing)} LoRA tensors, e.g. {sorted(missing)[:3]}")
