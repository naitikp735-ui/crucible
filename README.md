# Crucible

A fully local, autonomous AI-model lab for Apple Silicon Macs. Pick a small MLX model, chat with it, upload your own dataset, fine-tune it with real observable loss and a live weight-change "brain" view, compare base vs. tuned side by side, fuse the adapter into a standalone model, and serve it on a key-protected local OpenAI-compatible API.

- **$0, zero cloud**: everything runs on this Mac with [MLX](https://github.com/ml-explore/mlx) and `mlx-lm`. The only network use is downloading model weights from Hugging Face (and only if you pick a model that isn't local yet).
- **No Docker, no Node bundler**: Python 3.11 (via `uv`) + FastAPI backend; the frontend is plain HTML/CSS/ES modules served by the same process.
- **No external APIs** for training, evaluation, or serving.

---

## Run it

Requirements: Apple Silicon Mac (tested on M5 / 16 GB / macOS 27.2.1), [`uv`](https://docs.astral.sh/uv/) (`/opt/homebrew/bin/uv` or on `PATH`).

```bash
cd "/Users/naitik/Documents/Default Project/Crucible"
./run.sh
```

`run.sh` creates `.venv` (Python 3.11) with `uv` if it doesn't exist, installs `requirements.txt` on first run, and starts the app on **http://127.0.0.1:7860**. It binds to localhost only. `Ctrl+C` stops it. If `.venv` already exists (it does in this folder), startup is immediate.

The default model (`Qwen2.5 0.5B Instruct 4-bit`, ~0.3 GB) and a 42-row sample dataset ("Hardware shop Q&A") are already present, so you can go from launch to a trained, served model in under a minute without downloading anything.

### First-run walkthrough

| Step | Screen | What to do |
| --- | --- | --- |
| 1 | **Lab** (`#/`) | Wizard rail: Model → Chat → Data → Train → Evaluate → Export. Pick the default 0.5B model (or download 1.5B / 3B, or paste any Hugging Face MLX repo id). |
| 2 | **Playground** (`#/playground`) | Chat with the base model or a fused model. Streaming tokens, temperature, stop, 👍/👎 feedback. |
| 3 | **Datasets** (`#/datasets`) | Upload JSONL/CSV (chat `messages` format, `prompt`/`completion`, or arbitrary columns via mapping). See validation, dedupe, oversized-row drops, 90/10 split, and preview. The built-in sample is ready to use. |
| 4 | **Train** (`#/train`) | Adjust iterations / LR / LoRA layers / batch / seq length. The **PREFLIGHT PLAN** card shows rows, split, epochs, checkpoints, RAM estimate and blockers. Press **Start training**. |
| 5 | **Run** (`#/train/RUN_xxx`) | Live **Loss** tab (real train + validation loss, tok/s, peak memory, log console) and **Brain** tab (real LoRA weight-delta graph + real next-token probability comparison). Stop, resume from last checkpoint, or fuse. |
| 6 | **Evaluate** (`#/evaluate/RUN_xxx`) | Side-by-side base vs. adapter answers on held-out prompts from the run's `valid.jsonl`. Vote which is better; win rate updates. |
| 7 | **Export & Serve** (`#/export/RUN_xxx`) | Fuse the adapter into `data/models/fused/RUN_xxx`, start the local API on `127.0.0.1:8080` (auto-next free port if busy), copy the generated key and curl / JS / Python snippets, send an in-app test message, stop when done. |
| 8 | **Runs** (`#/runs`) | All runs with status, loss, verdict, duration; open one to replay loss + brain; delete runs (blocked while the run is training/serving). |

A persistent **Run card** on the right (drawer behind the top-bar button on narrower windows) shows the active job, download progress, or the API server status and key on every screen.

---

## What is real (and how)

### 1. Data preparation (`app/data_prep.py`)
- Accepts JSONL with `messages` (ShareGPT/OpenAI style), `prompt`/`completion`, or CSV with column mapping.
- Counts and drops empty rows, invalid rows, and duplicates (content-hash dedupe).
- Drops rows longer than the chosen `max_seq_length` after tokenizing with the model's real tokenizer.
- Deterministic 90/10 train/held-out split (at least one validation row when ≥2 rows exist). Only training rows are shown in the preflight sample.
- Training uses `--mask-prompt`, so loss is computed on assistant tokens only.

### 2. Training (`app/train_worker.py` → `mlx_lm.lora.train_model`)
- Real LoRA fine-tuning through `mlx-lm 0.32.2` (`--fine-tune-type lora`, rank 8, `--num-layers` trainable layers on top of the stack, `--mask-prompt`, `--save-every`).
- Every number on screen comes from `mlx_lm`'s training callback or output: train loss, validation loss, tokens/sec, peak memory, iteration. Nothing is simulated.
- Checkpoints save every **10 iterations** for runs ≤60 iters (so a 40-iter run yields 4 checkpoints) and every **20 iterations** above that. `adapters.safetensors` lives in `data/adapters/<RUN_ID>/`; a copy of each step's adapter is kept in `data/runs/<RUN_ID>/checkpoints/`.
- **Stop** terminates the trainer and keeps the most recent complete checkpoint and adapter; the run is marked `stopped`.
- **NaN/Inf guard**: if loss becomes non-finite, training is killed, the last good checkpoint is restored as `adapters.safetensors`, and the run is marked `failed` with an explanation.
- Verdict is computed from real train/val curves (`app/brain.py`): `still improving` (<final vs initial), `converged`, `overfitting — valid loss rising`, or a warning when final loss ≥ initial loss.

### 3. Brain projection (`app/brain.py`, `app/brain_probe.py`, `static/js/brainview.js`)
This is a **data visualization of real adapter weights**, not a recording of neurons:
- At every checkpoint the supervisor reads the saved `adapters.safetensors`. For each trained module (`q, k, v, o, gate, up, down`) in each trained layer it computes the Frobenius norm of the actual LoRA delta `‖scale · B·A‖_F` (`A` is `(in, rank)`, `B` is `(rank, out)`, so `(A @ B) * scale` is the true weight update). The node's size and brightness encode that normalized norm; color hue stays flat graphite/lime (no glow).
- The graph layout follows the model architecture: one row per layer, seven modules per row; attention wiring `q→k→v→o`, MLP wiring `o→gate→up→down`, and vertical flow edges `down(layer L) → q(layer L+1)`. Edge brightness/width come from adjacent real norms. Pulses animate only when a new real log tick arrives during live training and freeze when stopped.
- **Confidence strip**: for a fixed held-out prompt (first validation user message) the app runs a real forward pass with the base model and with each probed adapter checkpoint, and shows the top-5 next-token probabilities for both. Probed steps: first, last, and evenly sampled checkpoints (all checkpoints when there are ≤6).
- Honesty label is always visible: *"Real signals: adapter weight change, next-token probabilities. Sampling: 8 of 24 layers, 56 of 168 modules. Not a literal brain."* plus the last-checkpoint timestamp.
- Everything is stored in `data/runs/<RUN_ID>/brain.json`, so opening a finished run replays real loss and brain snapshots from disk (snapshot scrubber between checkpoints).
- Rendering: Canvas 2D, capped at 30 fps, pauses when the tab is hidden or the Brain tab is not active, and honors `prefers-reduced-motion` (no pulses/sweeps, instant transitions).

### 4. Evaluation (`app/eval_worker.py`)
- Base vs. adapter (or fused) answers generated sequentially on this Mac with temperature and max tokens you choose; default prompts come from the run's held-out validation rows (never seen in training).
- Votes (base / adapter / tie) are stored in SQLite (`data/app.db`) and summarized as a win rate; a "blind" toggle hides which side is which while you judge.

### 5. Fuse, serve, chat
- **Fuse** runs `mlx_lm fuse` and writes a standalone model to `data/models/fused/<RUN_ID>`. Fused models appear in Playground and in Export & Serve source choices.
- **Serve** launches `mlx_lm.server` on an internal localhost port and puts a small FastAPI reverse proxy (`app/api_proxy.py`) in front on **127.0.0.1:8080** (or the next free port). The proxy requires `Authorization: Bearer crk_…` (401 otherwise), rewrites the client-supplied `model` field to the upstream `"default_model"`, and presents the model id as `crucible` on `/v1/models`. Works with curl, the OpenAI JS/Python SDKs, or any OpenAI-compatible client.
- **Chat** in the Playground streams tokens over Server-Sent Events (`/api/chat`), runs in a subprocess per request, and supports stopping mid-stream.

---

## Verify it

```bash
cd "/Users/naitik/Documents/Default Project/Crucible"

# 1) Unit tests: dataset validation/conversion, job state machine, brain delta math & verdicts
.venv/bin/python -m pytest tests/ -q
# -> 12 passed

# 2) Full acceptance smoke test (starts its own server if none is running)
.venv/bin/python scripts/smoke_test.py
```

`scripts/smoke_test.py` drives the real HTTP API end to end: ensures the default 0.5B model is local (downloads it only if missing) → uploads `examples/sample-hardware-shop.jsonl` → preflight → starts a 40-iteration training run → waits for completion → asserts real train/valid loss was logged and final loss < initial loss → asserts a non-empty `adapters.safetensors` → verifies `brain.json` has ≥3 real snapshots with changing module Δ-norms and base-vs-adapter top-token probabilities that differ → evaluates two held-out prompts and asserts base and adapter outputs differ → fuses the adapter → starts the key-protected API → asserts 401 without the key → sends a real `curl` chat completion (model `"crucible"`) and checks the reply → tests the in-app endpoint → stops the API and confirms the port is released. It finishes in ~20–40 seconds on an M5 and keeps the run under `data/runs/`.

To run the smoke test against a server you already launched with `./run.sh`, pass `--no-spawn`; to target another port, pass `--port 7870` (or `CRUCIBLE_PORT`).

Screenshots captured during verification live in `screenshots/` (home, models, playground, datasets, train config, run loss, run brain, run replay, evaluate, export, runs at 1280×800 and 1440×900).

---

## Project layout

```
Crucible/
├── run.sh                      # one-command launcher
├── requirements.txt
├── app/
│   ├── main.py                 # FastAPI routes + static hosting
│   ├── config.py               # paths, catalog, Python/uv resolution
│   ├── db.py                   # SQLite store (datasets, runs, votes, datasets meta)
│   ├── data_prep.py            # parse / validate / dedupe / tokenize / split
│   ├── jobs.py                 # single-active-job manager: download, train, brain probes, fuse, serve
│   ├── train_worker.py         # mlx_lm.lora wrapper emitting @@C@@ JSON events
│   ├── brain.py                # LoRA delta norms, verdict logic, snapshot helpers
│   ├── brain_probe.py          # real base/adapter next-token top-5 forward passes
│   ├── eval_worker.py          # base vs adapter generation
│   ├── chat_worker.py          # streaming chat child process
│   └── api_proxy.py            # bearer-auth proxy in front of mlx_lm.server
├── static/
│   ├── index.html
│   ├── styles.css
│   ├── fonts/                  # self-hosted Chakra Petch, IBM Plex Sans, JetBrains Mono
│   └── js/                     # app shell, API/UI/chart/brain modules, views/*
├── tests/test_backend.py       # 12 unit tests
├── scripts/smoke_test.py       # end-to-end acceptance test
├── examples/sample-hardware-shop.jsonl
├── data/                       # created at runtime: app.db, models/, datasets/, runs/, adapters/
└── screenshots/                # verification captures
```

Runtime data stays inside `data/`: `data/app.db` (SQLite), `data/models/qwen2.5-0.5b-instruct-4bit`, `data/models/fused/<RUN>`, `data/datasets/*.jsonl`, `data/runs/<RUN>/{config.json, train.jsonl, valid.jsonl, metrics.json, brain.json, checkpoints/}`, `data/adapters/<RUN>/`.

---

## Honest limits

- **Small models only.** The catalog is Qwen2.5 Instruct 4-bit at 0.5B, 1.5B and 3B (you can also enter a custom Hugging Face MLX repo id). 0.5B–3B is the tested range; bigger models were not tried and will not fit comfortably on a 16 GB machine once training overhead is added. Custom repos must be MLX-compatible (safetensors + tokenizer).
- **SFT only.** Training is LoRA supervised fine-tuning on chat-style (prompt → completion) data. No full fine-tuning, no DPO/RLHF, no vision, no pretraining from scratch.
- **Single job at a time.** Download, train, brain probing, fuse and serve share one job slot; a second job is refused with a clear message instead of competing for memory. Chat and evaluation are separate short-lived subprocesses and are blocked only by memory contention, not by the job slot.
- **LoRA rank is fixed at 8**, and `num_layers` selects the top `N` transformer layers (default 8 of 24), so only those layers/modules appear in the brain graph (labeled explicitly: 56 of 168 modules for the 0.5B model). Deltas are norms of real weight changes, not per-neuron activations.
- **Next-token probabilities in the Brain tab** come from one fixed held-out prompt per run (first validation user message) and top-5 tokens only. They are real forward-pass outputs, but one prompt does not characterize the whole model.
- **A 42-row sample dataset is a demo**, not a benchmark. With 4 held-out rows, loss curves and win rates are noisy. 40-iteration runs usually lower loss quickly; read the verdict as a heuristic, not proof of generalization.
- **The local API is localhost-only** (`127.0.0.1`) with a generated bearer key and no TLS. `mlx_lm.server` itself warns it is not hardened for production; do not expose the port to a network. Only one API server runs at a time; serving an adapter directly (unfused) uses the base model + adapter path instead of the fused folder.
- **Brain/replay probing adds time** to runs with many checkpoints because each probed checkpoint loads the base model + adapter for one forward pass. For long runs, probing is sampled (first, last, and up to six evenly spaced checkpoints).
- **Restart behavior**: jobs are in-process. If the Crucible server itself is killed mid-job, the job is marked failed on next start ("Any saved checkpoint was kept"), and the API server is not auto-restarted; start it again from Export & Serve. Reloading the browser page is safe — it re-attaches to running jobs by polling.
- **No GPU dashboard / no telemetry / no multi-user accounts.** One local user, one browser machine.

### Stretch goals — status

All stretch items were intentionally **skipped** so the acceptance-critical flow stays small and reliable:

| Stretch idea | Status | Where it would go |
| --- | --- | --- |
| DPO / preference tuning from feedback pairs | Skipped | Playground feedback is stored, but training only SFT. Would require a DPO-capable trainer (not in `mlx-lm 0.32.2`'s `lora` command). |
| Activation-capture neuron view | Skipped | Brain tab visualizes real LoRA weight deltas; capturing per-neuron activations would need hooks in the model forward pass. |
| GGUF export via `llama.cpp` (`mlx_lm fuse --export-gguf`) | Skipped | Export screen fuses to an MLX model only; no `llama.cpp` dependency or conversion pipeline is bundled. |
| Ollama import | Skipped | Serving uses `mlx_lm.server` behind Crucible's own proxy; no Ollama integration. |

---

## Troubleshooting

- **Port 7860 already in use** — `run.sh` refuses to start and tells you; stop the other process or set `CRUCIBLE_PORT=7870 ./run.sh` (the smoke test accepts `--port`).
- **First download is slow** — 1.5B is ~1 GB and 3B ~2 GB over Hugging Face; the Models screen shows progress and logs, and the default 0.5B is already local.
- **Model download interrupted** — the job is marked failed with the error; press Download again. Partial files stay in the Hugging Face cache and are resumed.
- **Training refuses to start** — read the PREFLIGHT PLAN card: it shows the exact blocker (dataset too small, model missing, RAM estimate too close to available memory, or another job is running).
- **API test fails** — check the Run card on the right: it shows whether the server is still loading or exited, with the log tail. If port 8080 was busy, the API uses the next free port and the Export screen shows the actual URL.
