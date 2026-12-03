# kestrel

kestrel reads **your own X home feed** and suggests what to post: originals, replies and quote posts. It does
not use the X API. Drafts come from Inkling-2-Mini with the
[tweet writer v5](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5) LoRA, re-trained here from the
published recipe; the weights ship in [`model/`](model/README.md). Every draft then goes through v5's
anti-AI-slop voice gate and a 3-model human-vs-AI detector. kestrel never posts, likes, follows or replies; you
do.

You can drive it from the command line, from Claude Code or any other MCP client, or from a remote agent over
HTTP.

## What you need

| Your machine | What you get |
| --- | --- |
| Apple Silicon Mac, 32 GB+ memory | The full local writer: no API keys, nothing leaves the machine. The writer peaks around 26 GB, plus ~3 GB for the detector. |
| Anything else (Linux, Windows, smaller Macs) | The same pipeline with a different writer: the original v5 on [Tinker](https://tinker-console.thinkingmachines.ai) (`TINKER_API_KEY`), or a general chat model with v5's system prompt (lower quality, labelled `fallback:`) through OpenRouter or a local server such as Ollama or LM Studio. |
| Apple Silicon Mac, 48 GB+ | Also lets you re-train the writer yourself (`kestrel train all`, about 5 hours). |

Python 3.12+ and [uv](https://docs.astral.sh/uv/). Feed capture uses Chrome or Chromium through Playwright.

## Quick start

```bash
git lfs install                       # the writer weights (740 MB) are stored with Git LFS
git clone <this repo> kestrel && cd kestrel
uv sync --all-extras                  # MLX (Apple Silicon only), detector, capture, Tinker client
cp .env.example .env                  # optional: keys and settings, see "Configuration"
uv run kestrel detector download      # ~2.8 GB, enables the human detector
uv run kestrel login                  # sign in to X once in the window that opens
cp profile.example.md my-profile.md   # edit: your handle, topics, facts, what to avoid
uv run kestrel profile --set my-profile.md
uv run kestrel doctor                 # shows which writer, LLM and detector are in use
```

If you cloned without Git LFS, run `git lfs pull`. Until you do, `model/` holds only pointer files and
kestrel falls back to the next writer.

Then:

```bash
uv run kestrel capture --posts 80          # scroll your home timeline (opens a window; reads only)
uv run kestrel digest                      # what is moving: trending terms, reply and quote targets
uv run kestrel write "shipped offline mode, sync conflicts were the hard part" -n 8
uv run kestrel write "same here, conflicts took longer than the app" --kind reply --target <post id>
uv run kestrel suggest --count 6           # picks topics too (needs an LLM, see below)
uv run kestrel check "a draft of your own" # voice gate + p_human
uv run kestrel mark <suggestion id> posted --url https://x.com/you/status/…
```

A **spark** is your point as an 8–18 word rough note ("shipped offline mode, sync conflicts were the hard
part"). The writer turns it into a tweet. It was trained to keep to the facts in the spark, and the gate drops
drafts that add any.

## How it works

```
your X timeline ──(kestrel capture in your signed-in browser, or an agent's browser)──► ingest_feed
                                                                                        │
feed_digest: trending terms · reply targets (fresh, moving, not buried) · quote targets · your profile
                                                                                        │
sparks: 8-18 word rough notes of your point (from you, your agent, or the LLM in `suggest`)
                                                                                        │
writer (Inkling-2-Mini + v5 LoRA) × N drafts ─► voice gate v5 + faithfulness ─► detector p_human ─► LLM judge
                                                                                        │
                                                       ranked drafts, saved; mark posted/dismissed
```

| Piece | Runs | Needs |
| --- | --- | --- |
| Writer: Inkling-2-Mini + the LoRA in `model/` | locally on Apple Silicon (MLX) | the `local` extra, ~26 GB memory |
| Writer, alternative: the original `unbiased_writer_v5-rest-final` | Tinker (it cannot be downloaded) | `TINKER_API_KEY` |
| Writer, fallback: a general model with v5's system prompt | any OpenAI-compatible endpoint | an LLM (below) |
| Voice gate v5 + spark faithfulness | locally, pure Python | nothing |
| Human detector (ModernBERT + DeBERTa-v3-large + RoBERTa, 92.6% AUC) | locally, MPS/CUDA/CPU | `kestrel detector download` |
| Sparks for `suggest`, logic + engagement judge | any OpenAI-compatible endpoint | an LLM (below) |
| Feed capture | your Chrome via Playwright, with its own persistent profile | `kestrel login` once |
| Store | SQLite in `~/.kestrel` | nothing |

The writer was trained on two prompt shapes (`Spark: …` and `Quote-tweeting:\n"…"\n\nSpark: …`), and kestrel
uses them verbatim. Replies use the quote shape, because v5 never saw a reply format. v5's companion "hit
predictor" was never published, so engagement is judged by the LLM instead, when one is configured.

With `KESTREL_WRITER=auto` (the default), kestrel picks the first writer that is available: the local LoRA,
then Tinker, then the LLM. `kestrel doctor` shows which one it picked.

## Configuration

Settings come from the environment, from `.env` in the repo, or from `.env` in the data directory.

| Variable | Default | What it does |
| --- | --- | --- |
| `KESTREL_DATA_DIR` | `~/.kestrel` | SQLite store, profile, X browser profile, training runs |
| `KESTREL_WRITER` | `auto` | `auto`, `local`, `tinker` or `llm` |
| `KESTREL_WRITER_ADAPTER` | see below | LoRA folder for the local writer |
| `TINKER_API_KEY` | — | the original v5 on Tinker |
| `KESTREL_LLM_BASE_URL` | OpenRouter | any OpenAI-compatible `/v1` endpoint |
| `KESTREL_LLM_API_KEY` / `OPENROUTER_API_KEY` | — | the key for that endpoint (local servers usually need none) |
| `KESTREL_LLM_MODEL` | `deepseek/deepseek-v4.1-flash` | model name at that endpoint |
| `KESTREL_DETECTOR` | `auto` | `auto` (on once the weights are downloaded), `on` or `off` |
| `KESTREL_HOST`, `KESTREL_PORT` | `127.0.0.1`, `4101` | HTTP MCP server |
| `KESTREL_TOKEN` | — | bearer token; the HTTP server will not start without one (`kestrel token` makes one) |
| `KESTREL_ALLOWED_HOSTS` | — | extra `Host` names allowed through, comma separated |
| `KESTREL_TRAIN_TOKENS` | `300` | tokens per training micro-batch; raise it on a 64 GB+ Mac to train faster |

The LLM is enabled when you set either a key or a base URL. It is optional: it writes sparks for `suggest`,
judges logic and hook, and is the last-resort writer. To keep everything on your machine, point it at a local
server:

```bash
# Ollama
KESTREL_LLM_BASE_URL=http://127.0.0.1:11434/v1
KESTREL_LLM_MODEL=llama3.1                   # any model you have pulled
```

The local writer uses `KESTREL_WRITER_ADAPTER` if it is set. Otherwise it uses your own `kestrel train`
output in `~/.kestrel/writer-v5-local` if that exists, and otherwise the bundled `model/`.

## Use it from an agent

### Claude Code

`.mcp.json` registers the stdio server for sessions opened in this folder, and `.claude/skills/kestrel` holds
the workflow ("scroll my X and suggest posts"). To use it from any folder:

```bash
claude mcp add kestrel -s user -- uv run --directory /path/to/kestrel kestrel serve
mkdir -p ~/.claude/skills && ln -s /path/to/kestrel/.claude/skills/kestrel ~/.claude/skills/kestrel
```

### Other MCP clients (Cursor, Claude Desktop, …)

Any client that launches stdio servers works:

```json
{ "mcpServers": { "kestrel": { "command": "uv", "args": ["run", "--directory", "/path/to/kestrel", "kestrel", "serve"] } } }
```

The server's instructions describe the workflow, and `.claude/skills/kestrel/SKILL.md` is plain markdown that
you can paste into any agent as a prompt.

### Remote agents (HTTP)

`uv run kestrel serve --http` serves Streamable HTTP MCP at `http://127.0.0.1:4101/mcp`. It requires
`Authorization: Bearer $KESTREL_TOKEN` and leaves `GET /health` open. Hosts other than loopback must be listed
in `KESTREL_ALLOWED_HOSTS`. Put HTTPS in front of it, for example with `tailscale serve`.
[docs/outpost.md](docs/outpost.md) walks through one such setup end to end.

### Running on a server

kestrel can run on a server, with two caveats. Feed capture needs a signed-in browser, so it stays on your own
machine, or your agent's browser sends posts through `ingest_feed`. The detector needs ~3 GB of memory. Keep
`KESTREL_DATA_DIR` on a persistent volume.

## The writer

The published v5 writer exists only as a Tinker sampler checkpoint, which cannot be downloaded. Its recipe and
data are public (MIT), so kestrel repeats them on Apple Silicon with
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm), which loads the native Inkling-2-Mini checkpoint. The result is
[`model/`](model/README.md).

| Stage | What it does (same as `train_writer_v5.py` / `polish_writer_v5_rest.py`) |
| --- | --- |
| `sft` | LoRA rank 32 on 619 spark → real-tweet pairs, 3 epochs, batch 16, Adam(0.9, 0.95), lr 9e-5 decayed per epoch |
| `mine` | 8 drafts per spark at temperature 0.76 over 260 sparks; keep the gate-clean, faithful drafts with p_human ≥ 0.55 that pass the base model's logic check |
| `joint` | a fresh LoRA on the 619 tweets plus the winners twice, 3 epochs, batch 24 |

The LoRA follows Tinker's layout for Inkling-2-Mini (`src/kestrel/lora.py`). It puts rank 32 on attention, on
the LM head, and on all 128 routed experts of every layer, with the hidden-side factor shared across experts as
Tinker does. That is 371M parameters.

Scores on the 71 held-out sparks, with the same detector (one draft per spark):

| | Run 1 (attention only, 22M) | Run 2 (Tinker layout, 371M) = `model/` | Published v5 |
| --- | --- | --- | --- |
| SFT mean p_human | 27.7% | 35.8% | 36.0% |
| Final mean p_human | 27.4% | 34.0% | 40.5% |
| Final: passes 0.5 / voice-clean / fact-grounded | 18.3% / 87.3% / 98.6% | 22.5% / 88.7% / 91.5% | — / — / 95.8% |
| ReST winners | 110 of 260 sparks | 138 | 149 |

- **Noise.** Each mean has a standard error of about 2.5–3 points.
- **Run 2 vs run 1.** Run 2 is better by 6.6 points (paired SE 3.0), and its SFT stage matches the published one.
- **The remaining gap.** Run 2's mining and joint stages do not add the published +4.5 points (final minus SFT is −1.8, paired SE 3.3). The known difference there is the unpublished hit predictor: kestrel picks winners by p_human alone.
- **The detector is not the gap.** It reads the held-out real tweets at 59.5%, matching the published 59.3%, so the gap is in the writer.

[docs/writeup.md](docs/writeup.md) tells the whole story.

To train your own (an Apple Silicon Mac with 48 GB, about 5 hours; it peaks at 42–44 GB):

```bash
uv run kestrel train all     # sft -> mine -> joint; log in ~/.kestrel/train/train.log
uv run kestrel train eval    # re-score the result on the held-out sparks
```

The result goes to `~/.kestrel/writer-v5-local` and takes over from the bundled adapter. To compare runs,
`kestrel train eval --adapter <folder>` scores any adapter folder, and `--adapter base` scores the base model.

## Tests

```bash
uv run pytest      # gate self-tests from the model repo, feed ranking, pipeline, config, LoRA layout,
                   # MCP over memory and HTTP, extractor JS in headless Chrome against a fixture timeline
uv run ruff check src tests && uv run ruff format --check src tests
```

## Credits and license

kestrel is MIT ([LICENSE](LICENSE)). The voice gate, writer prompts, detector method and weights, training
recipe and data come from [poseljacob/Inkling-2-Mini-tweet-v5](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5)
(MIT). The LoRA in `model/` adapts
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0, with
its acceptable use policy). See [NOTICE](NOTICE).
