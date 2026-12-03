# kestrel: re-training a tweet writer on a laptop

kestrel suggests what to post on X. It reads your own home timeline, finds what is moving, and has a small
fine-tuned model draft replies, quote posts and originals. It then throws away every draft that sounds like
AI. This write-up covers what it does, how the pieces fit, and the part that took the most work. The writer
it is built on could not be downloaded, so I re-trained it from its published recipe on a MacBook and got
most of the way to the original's scores.

## The problem

AI tools are good at writing a tweet that reads as a press release. "Excited to announce…", "Here's the
thing:", "It's not X, it's Y", an em-dash in every sentence. People on X spot these instantly. A useful post
assistant has to do three things that a general chat model does badly:

1. **Know what is happening in your corner of X**, not on X in general.
2. **Say your point in your words**, without adding facts you did not give it.
3. **Not sound like a model.**

kestrel handles the first with your own feed and the second with a "spark", a rough note of your point. For
the third it uses a model trained for exactly this, plus filters that check its output.

## The pipeline

```
your timeline ─► digest ─► sparks ─► writer × N ─► voice gate ─► human detector ─► judge ─► you
```

**Reading the feed, without the X API.** kestrel scrolls your home timeline in a real, signed-in Chrome
through Playwright, with its own browser profile. It also hands the same extraction script to any agent that
has a browser. The script reads each post's text, author, time and counts from the page. Nothing is posted,
liked or followed, and kestrel never touches your password or cookies.

**Digest.** From the stored posts it computes the terms that are trending in your feed, plus reply targets.
A good reply target is fresh, moving, and not yet buried under hundreds of replies, which is where a small
account gets seen. It also picks a few quote targets, and it uses your profile (handle, topics, facts you
allow, things to avoid) to stay on your subjects.

**Sparks.** You, your agent, or an optional LLM write each point as an 8–18 word rough note: *"shipped
offline mode, sync conflicts were the hard part, took longer than the whole app"*.

**Writer.** Inkling-2-Mini (Thinking Machines' open MoE model) with the *tweet writer v5* LoRA by poseljacob,
which was trained to turn sparks into tweets that pass for human. kestrel samples several drafts per spark.

**Voice gate.** This is v5's own deterministic filter, ported verbatim. It covers the antithesis pattern
("not X, it's Y"), announcement openers, crutch words, em-dashes, hashtags, emoji and the like. A separate
faithfulness check drops drafts that invent facts the spark did not contain.

**Human detector.** v5's 3-model ensemble (ModernBERT, DeBERTa-v3-large, RoBERTa; 92.6% AUC on its test
set) gives each surviving draft a `p_human`.

**Judge (optional).** A general LLM checks that each draft makes sense and rates its hook. This stands in
for v5's engagement predictor, which was never published.

The ranked drafts are saved, and you mark the one you post. kestrel itself never posts.

## The model that could not be downloaded

v5's model card points to a Tinker sampler checkpoint, `tinker://…/unbiased_writer_v5-rest-final`. Tinker
lets you sample from a checkpoint like that, but not download it. Sampling needs a paid Tinker account and
sends every spark to a remote service. I wanted kestrel to run entirely on the machine it is installed on.

Everything else *was* published under MIT: the training scripts, the 619 spark → real-tweet pairs, the 260
mining sparks, the 71 held-out evaluation sparks, the gate and the detector weights. The base model is open
(Apache 2.0). So the plan was to run the recipe again, locally.

The recipe has three stages:

| Stage | What it does |
| --- | --- |
| SFT | LoRA rank 32 on the 619 pairs, 3 epochs, batch 16, lr 9e-5 decayed per epoch |
| Mine (ReST) | 8 drafts per spark at temperature 0.76 for 260 sparks; keep the clean, faithful drafts with p_human ≥ 0.55 that pass a logic check by the base model |
| Joint | a fresh LoRA on the 619 pairs plus the winners, counted twice |

## Porting it to MLX

[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) loads Inkling-2-Mini natively. The checkpoint is ~20 GB:
24 layers, 128 routed experts with top-8 routing, the middle layers looped three times, and the experts stored
in NVFP4 and MXFP8. A few details mattered:

- **The prompt must match training token for token.** Tinker's `tml_v0` renderer at effort 0 and the model's
  own chat template with `reasoning_effort="none"` produce identical tokens, so kestrel uses the template.
- **One kernel has no backward pass.** Inkling's attention-mask Metal kernel is inference-only, so training
  swaps in the reference implementation and inference keeps the kernel.
- **Memory.** A 48 GB Mac holds the 20 GB of weights and the LoRA's factors, gradients and Adam state, with
  little room left for activations. Each 16-example batch is split into micro-batches of about 300 tokens, and
  their gradients are accumulated. LoRA factors and optimizer state are stored in FP32 and applied in BF16.
  Applying them in FP32 pushed the peak to 48 GB, and the Mac started swapping.

## Run 1: 27% where the original scored 40%

The first full run took 4 hours. Its final adapter scored a mean p_human of **27.4%** on the held-out sparks;
the published model scored **40.5%**.

The first suspect was the measuring stick. I scored the held-out *real* tweets with the local detector: 59.5%,
against the published 59.3%. So the detector matched, and the gap was in the writer.

The second suspect was the LoRA itself. I had put it on the attention and linear layers, the usual default,
which gave 22M trainable parameters. Tinker's cookbook has a table of its LoRA sizes per model, and for
Inkling-2-Mini at rank 32 it comes to **371M**. Tinker's LoRA also covers the LM head and every routed expert
in every layer. That was 17 times more capacity than run 1 had, and most of it was in the experts, where an MoE
model stores most of what it knows.

## Expert LoRA in MLX

Tinker adapts the experts in a "shared-outer" layout. For gate and up (hidden → expert), the factor on the
hidden side is shared by all 128 experts and the factor on the expert side is per expert. For down, it is the
other way round. kestrel's `lora.py` builds exactly that, and its per-part parameter counts equal Tinker's
table to the parameter.

The forward pass reuses the same routing as the base layer. It sorts tokens by expert when there are enough of
them, then applies the per-expert factor with `gather_mm`. One trap: mlx-vlm has fused decode kernels for expert
layers that read the quantized weights directly, and they would silently skip an adapter. kestrel's expert
module is its own type, so those fast paths never engage.

Before spending another five hours, I checked:

- A fresh adapter changes nothing (zero difference in output).
- Expert factors receive non-zero gradients.
- Save and reload are exact.
- A small dense reference of one expert matches.
- Short runs of every stage work end to end.

## Run 2: the SFT stage matches

| | Run 1 (22M) | Run 2 (371M) | Published |
| --- | --- | --- | --- |
| Mean p_human after SFT | 27.7% | **35.8%** | 36.0% |
| Mean p_human, final | 27.4% | **34.0%** | 40.5% |
| Drafts with p_human ≥ 0.5 | 18.3% | 22.5% | — |
| Mining winners (of 260 sparks) | 110 | 138 | 149 |

Run 2 took 4 h 48 min: SFT 41 min, mining 2 h 56 min, joint training 64 min, and about 4 minutes per eval.

These numbers need care. Each eval writes one draft per spark for 71 sparks, so each mean has a standard error of
about 2.5–3 points. The differences that hold up are these:

- **Run 2 beats run 1 by 6.6 points** (paired standard error 3.0). Training the experts was the missing piece.
- **Run 2's SFT stage matches the published one** (35.8% vs 36.0%).
- **Its ReST stage did not help.** The published ReST stage added 4.5 points. Here final minus SFT is −1.8, which
  is within noise.

The remaining gap is therefore in mining and joint training. The known difference there is the published hit
predictor, which scored each draft's likely engagement and made up 30% of the published winner selection. It was
never released, so kestrel picks winners by p_human alone. Run 2 found almost as many winners (138 vs 149) with
a high mean p_human (0.75), but they may not be the same *kind* of winner.

## Shipping the weights

The trained adapter is 1.5 GB in FP32. Every factor is applied in BF16 anyway, so storing it in BF16 halves the
file to 742 MB. On a test prompt the logits move by at most 0.001, and greedy decoding gives the same text. The
file lives in `model/` through Git LFS.

kestrel picks the adapter in this order: `KESTREL_WRITER_ADAPTER` if set, then your own `kestrel train` output,
then the bundled `model/`. Inference peaks around 26 GB, so any Apple Silicon Mac with 32 GB runs the full
writer with no keys and no network.

Anyone else gets the same pipeline with a different writer:

- the original on Tinker,
- or any OpenAI-compatible model with v5's system prompt, through OpenRouter or a local server such as Ollama
  or LM Studio. These drafts are labelled `fallback:` so they are never mistaken for v5's.

## Limits and responsible use

- **It is a drafting tool.** It suggests; you choose, edit and post under your own name. It has no posting code.
- **Scrolling X with automation** may conflict with X's terms. kestrel reads only your own timeline, at reading
  pace, in a browser you signed in to. Whether to use it is your call.
- **"Passes for human" is a statistical claim** about one detector, measured on short English tweets. Treat
  `p_human` as a style score.
- The adapter runs only through kestrel's MLX code. PEFT and vLLM do not read Tinker's expert layout as it is.

## What would close the rest of the gap

- **Score with several drafts per spark.** This shrinks the noise enough that one-point changes show up.
- **Run a second mining round from run 2's writer.** A better writer finds more and better winners.
- **Add a stand-in for the hit predictor.** For example, a small model trained on likes and reply counts from
  your own captured feed would make winner selection closer to the original.

The code, the adapter and the training logs are in this repository.
