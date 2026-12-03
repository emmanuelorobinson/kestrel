# AGENTS.md — kestrel

If this checkout sits inside a larger workspace with its own `AGENTS.md`, read that first. This file covers
kestrel only.

## What it is

Python 3.13 (uv) package. Reads the person's X home feed through a browser (never the X API), and drafts
originals, replies and quotes with the Inkling-2-Mini tweet writer v5: re-trained locally with MLX from the
published recipe (`kestrel train`; the result ships in `model/` via Git LFS), or the original on Tinker, or a
general LLM as fallback. Exposes an MCP server (stdio for local clients, Streamable HTTP + bearer token for
remote agents) and a CLI. See `README.md`; `docs/writeup.md` is the long version.

Why Python, not Rust: every heavy part is Python-native and GPU-bound (mlx-vlm for the local writer, Tinker SDK
+ tinker-cookbook for the remote one, torch for the detector). A Rust layer would only wrap these.

## Layout

`src/kestrel/`: `gate.py` (voice gate v5, ported verbatim), `writer.py` (writer choice, Tinker v5 / OpenRouter
fallback, training prompt formats), `mlx_writer.py` (Inkling-2-Mini + LoRA on MLX), `lora.py` (Tinker's LoRA layout, incl. the experts), `train.py` (local re-train of
the v5 LoRA: sft, mine, joint, eval), `detector.py` (3-model ensemble), `feed.py` (normalising and ranking posts),
`store.py` (SQLite), `pipeline.py` (`Engine`), `server.py` (MCP), `cli.py`, `capture.py` +
`extract_feed.js` (Playwright capture; the same JS is served to agents by `feed_extractor`).
`.claude/skills/kestrel/SKILL.md` is the agent workflow. `docs/outpost.md` is a remote-agent example.
`model/` is the bundled writer LoRA (`model/README.md` is its card).

## Rules

- **Never post, like, follow or reply on X.** kestrel reads and drafts. Capture only scrolls and reads.
- **Do not change the gate's patterns or thresholds or the writer's system prompt and prompt shapes**
  (`gate.py`, `WRITER_V5_SYSTEM`, `build_prompt`). They match what the v5 checkpoint was trained and filtered
  against. Additions go in a separate, clearly named check. `tests/test_gate.py` holds the published
  self-tests; they must keep passing.
- `train.py` follows the published recipe (hyperparameters, data, filters, `LOGIC_CHECK_SYSTEM`). Change it only
  to fix a bug or a local limitation, and say so in its docstring. Training swaps Inkling's attention-mask Metal
  kernel (no backward pass) for the reference branch; inference keeps the kernel.
- Training needs ~42–44 GB peak (`TOKEN_BUDGET` in `train.py`). Do not run it while another large model is loaded.
- Third-party code is MIT (poseljacob/Inkling-2-Mini-tweet-v5); keep `NOTICE` and the module docstrings.
- The MCP HTTP server defaults to port 4101.
- `model/adapters.safetensors` is the published writer. Replace it only with a run that scores at least as well
  on `kestrel train eval`, and update `model/README.md`, `model/eval.json` and the README table with it.
- The repository is public: no personal data, handles, paths or hostnames in code, tests, fixtures or docs.
- Data: SQLite at `$KESTREL_DATA_DIR` (default `~/.kestrel`); it is a local single-user tool. The browser profile there holds the person's X session: never read, copy or print its cookies.
- Secrets: `TINKER_API_KEY`, `OPENROUTER_API_KEY` / `KESTREL_LLM_API_KEY`, `KESTREL_TOKEN` in the gitignored
  `.env`. Names only in docs.
- The HTTP server refuses to start without `KESTREL_TOKEN`; keep it that way.

## Commands

`uv sync --all-extras` · `uv run pytest` · `uv run ruff check src tests` · `uv run ruff format src tests` ·
`uv run kestrel doctor` · `uv run kestrel serve [--http]` · `uv run kestrel train all|sft|mine|joint|eval`
