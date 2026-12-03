# kestrel writer: Inkling-2-Mini tweet writer v5, re-trained locally

A LoRA for [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). It turns
a rough note (a "spark") into a tweet that reads as written by a person. It was trained by `kestrel train all`
on an M5 Pro (48 GB) with MLX, from the published recipe and data of
[poseljacob/Inkling-2-Mini-tweet-v5](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5). It is a
re-training, not the published checkpoint, which exists only on Tinker.

| File | What it is |
| --- | --- |
| `adapters.safetensors` | 434 LoRA factors, BF16, 742 MB (Git LFS) |
| `adapter_config.json` | `{"kestrel_layout": "tinker", "rank": 32, "alpha": 32.0}` |
| `kestrel_train.json` | the recipe it was trained with |
| `eval.json` | held-out scores and mining statistics |

## Layout

The layout is Tinker's LoRA for Inkling-2-Mini, rank 32, alpha 32, 371.1M parameters:

- attention: q, k, v, o, the attention gate and `r_proj`, in all 24 layers (19.6M)
- the LM head (6.5M)
- gate, up and down of all 128 routed experts in every layer (345.0M). The factor on the hidden dimension is shared by all experts; the factor on the expert dimension is per expert.

Tensor names follow mlx-vlm's module paths for Inkling-2-Mini, for example
`language_model.model.layers.0.mlp.switch_mlp.lora_up.lora_b`. `src/kestrel/lora.py` builds the modules,
loads the file and applies it. Other runtimes (PEFT, vLLM) do not read this layout as it is.

## Prompt format

Use the system prompt `WRITER_V5_SYSTEM` from `src/kestrel/writer.py`. The user turn is either
`Spark: <note>` or `Quote-tweeting:\n"<post>"\n\nSpark: <note>`. Render it with the model's chat template at
`reasoning_effort="none"`, and sample at temperature 0.72–0.76 with no top-p or top-k.

## Scores

Scored on the 71 held-out sparks, one draft each, with v5's own 3-model detector:

| | This adapter | Published v5 |
| --- | --- | --- |
| Mean p_human after SFT | 35.8% | 36.0% |
| Mean p_human, final | 34.0% | 40.5% |
| Drafts with p_human ≥ 0.5 | 22.5% | — |
| Voice-clean / faithful / fact-grounded | 88.7% / 94.4% / 91.5% | — / — / 95.8% |

Each mean has a standard error of about 2.5–3 points. The published ReST stage added 4.5 points, which this
run's did not. Its mining picked winners by p_human alone, because the published hit predictor was never
released. See `../docs/writeup.md`.

## Memory

Inference peaks around 26 GB on Apple Silicon: the 20 GB base model, this adapter, and an FP32 copy of the LM
head.

## License and use

The base model is Apache 2.0 and comes with Thinking Machines' Model Acceptable Use Policy, which also applies
to this adapter. The training data and recipe are MIT (poseljacob). See `../NOTICE`.

The writer drafts tweets for a person to review and post themselves. Do not use it to run accounts that pass
as humans at scale, or to pass off AI text as human where that is deceptive or against the platform's rules.
