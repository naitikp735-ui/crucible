# Crucible

A fully local AI-model lab for Apple Silicon Macs. Pick a small MLX model, chat with it, upload your own dataset, fine-tune it with real observable loss and a live weight-change "brain" view, refine it from the best checkpoint, compare base vs. tuned side by side, verify what is on disk, fuse the adapter into a standalone model, test it through a key-protected local OpenAI-compatible API, and take it with you as a portable bundle.

- **$0, zero cloud**: everything runs on this Mac with [MLX](https://github.com/ml-explore/mlx) and `mlx-lm`. The only network use is downloading model weights from Hugging Face (and only if you pick a model that isn't local yet).
- **No Docker, no Node bundler**: Python 3.11 (via `uv`) + FastAPI backend; the frontend is plain HTML/CSS/ES modules served by the same process, with the **Quiet Graphite** UI.
- **No external APIs** for training, evaluation, or serving.
- **No mock metrics**: every number, file, log line, command, timestamp and checksum shown in the app comes from real MLX-LM work on this machine.

📘 **User guide (PDF):** [`docs/Crucible-User-Guide.pdf`](docs/Crucible-User-Guide.pdf) — also served by the app at `http://127.0.0.1:7860/guide` and linked in the sidebar.

---

## Run it

Requirements: Apple Silicon Mac (tested on M5 / 16 GB / macOS 27.2.1), [`uv`](https://docs.astral.sh/uv/) (`/opt/homebrew/bin/uv` or on `PATH`).

```bash
cd "/Users/naitik/Documents/Default Project/Crucible"
./run.sh
```

`run.sh` creates `.venv` (Python 3.11) with `uv` if it doesn't exist, installs `requirements.txt` on first run, and starts the app on **http://127.0.0.1:7860**. It binds to localhost only. `Ctrl+C` stops it. If `.venv` already exists, startup is immediate. Set `CRUCIBLE_PORT=7870 ./run.sh` to use another port.

The default model (`Qwen2.5 0.5B Instruct 4-bit`, ~0.3 GB) and a 167-row sample dataset ("Hardware shop Q&A") are already present, so you can go from launch to a trained, served model in under a minute without downloading anything.

### First-run walkthrough

| Step | Screen | What to do |
| --- | --- | --- |
| 1 | **Lab** (`#/`) | Wizard rail: Model → Chat → Data → Train → Evaluate → Export. Pick the active 0.5B model (or download 1.5B / 3B, or paste any Hugging Face MLX repo id). |
| 2 | **Models** (`#/models`) | Curated 4-bit catalog. **Use this model** makes a downloaded model the explicit active base for Home, Playground, Train and Export. |
| 3 | **Playground** (`#/playground`) | Chat with the base model, a trained adapter, or a fused model. Streaming tokens, temperature, stop, 👍/👎 feedback. Defaults to the active base model. |
| 4 | **Datasets** (`#/datasets`) | Upload JSONL/CSV (chat `messages` format, `prompt`/`completion`, or arbitrary columns via mapping). See validation, dedupe, oversized-row drops, 90/10 split, and preview. The built-in 167-row sample is ready to use. |
| 5 | **Train** (`#/train`) | Iterations (60 / 120 / 300 / 600 presets or 5–2000 custom), learning rate, LoRA rank (8 / 16 / 32), layers (or all layers), batch size, gradient accumulation, max sequence length. The **preflight plan** shows usable rows, split, epochs, trainable parameters, RAM estimate, a wall-clock estimate (from earlier runs when available) and warnings. Press **Start training**. |
| 6 | **Run** (`#/train/RUN_xxx`) | Live **Loss** tab (real train + validation loss, tok/s, peak memory, log console) and **Brain** tab (real LoRA weight-delta graph + real next-token probability comparison). After a run finishes or stops: switch the **active checkpoint** (final adapter or any saved step with its validation loss, e.g. the best-validation step), **refine / continue** (+60 / +120 / +300 or custom extra iterations), download the **portable bundle**, **remove the fused copy**, and open the collapsible **Proof & artifacts** panel. |
| 7 | **Evaluate** (`#/evaluate/RUN_xxx`) | Side-by-side base vs. adapter answers on held-out prompts from the run's `valid.jsonl`. Vote which is better; win rate updates. Uses the active checkpoint. |
| 8 | **Export & serve** (`#/export/RUN_xxx`) | Fuse the active checkpoint into `data/models/fused/RUN_xxx`, start the local API on `127.0.0.1:8080` (auto-next free port if busy), copy the generated key and curl / JS snippets, send an in-app test message, stop when done. Can also serve any downloaded base model — even with zero training runs. Warns when a fused copy is stale for the selected checkpoint. |
| 9 | **API tester** (`#/tester`) | Send a real chat completion to a loopback endpoint and inspect the actual HTTP status, latency, reply, raw JSON, request preview (key masked) and recent attempts. Prefills the running server's URL and key. Valid key → 200; wrong or empty key → real 401; offline server → real connection error. Non-loopback hosts are refused before any request is sent. |
| 10 | **Runs** (`#/runs`) | All runs with status, loss, verdict, duration; open one to replay loss + brain; delete runs (removes its folder, adapter, fused copy and exported bundle). |

A persistent **Run card** on the right (drawer behind the top-bar button on narrower windows) shows the active job, download progress, or the API server status and key on every screen. The sidebar footer opens the PDF user guide.

---

## What is real (and how)

### 1. Data preparation (`app/data_prep.py`)
- Accepts JSONL with `messages` (ShareGPT/OpenAI style), `prompt`/`completion`, or CSV with column mapping.
- Counts and drops empty rows, invalid rows, and duplicates (content-hash dedupe).
- Drops rows longer than the chosen `max_seq_length` after tokenizing with the model's real tokenizer.
- Deterministic 90/10 train/held-out split (at least one validation row when ≥2 rows exist). Only training rows are shown in the preflight sample.
- Training uses `--mask-prompt`, so loss is computed on assistant tokens only.

### 2. Training & refinement (`app/train_worker.py` → `mlx_lm.lora.train_model`)
- Real LoRA fine-tuning through `mlx-lm 0.32.2` (`--fine-tune-type lora`, rank 8/16/32, `--num-layers` top N layers or all layers, `--grad-accumulation-steps`, `--mask-prompt`, `--save-every`, `--seed`).
- Every number on screen comes from `mlx_lm`'s training callback or output: train loss, validation loss, tokens/sec, peak memory, iteration. Nothing is simulated.
- Checkpoints save more densely for short runs (every 10 iters up to 60, 20 up to 240, 50 up to 600, 100 up to 1200, 200 above). `adapters.safetensors` lives in `data/adapters/<RUN_ID>/`; a copy of each step's adapter is kept in `data/runs/<RUN_ID>/checkpoints/`, and the final adapter is preserved as `checkpoints/final.safetensors` when you switch away from it.
- **Checkpoint selection**: pick the final adapter or any saved step as the active adapter for Evaluate and Fuse. Switching copies that checkpoint over `adapters.safetensors` and records `active_checkpoint` in the run config. The fused model stores which checkpoint it was built from; if they diverge the UI shows a stale warning and Proof flags it.
- **Refine / continue**: start a new linked run (`resumed_from`) from the latest saved weights (or the selected checkpoint) with +60/+120/+300 or custom extra iterations and an optional learning-rate change. Rank and layer count stay fixed; the new run keeps its own config, logs, adapter, brain snapshots and checkpoints.
- **Stop** terminates the trainer and keeps the most recent complete checkpoint and adapter; the run is marked `stopped` (and can be refined later).
- **NaN/Inf guard**: if loss becomes non-finite, training is killed, the last good checkpoint is restored as `adapters.safetensors`, and the run is marked `failed` with an explanation.
- Verdict is computed from real train/val curves (`app/brain.py`): `still improving` (<final vs initial), `converged`, `overfitting — valid loss rising`, or a warning when final loss ≥ initial loss. Preflight warns about small datasets, sub-1-epoch runs, high repetition (>12 epochs), long runs, large ranks and oversized rows.

### 3. Brain projection (`app/brain.py`, `app/brain_probe.py`, `static/js/brainview.js`)
This is a **data visualization of real adapter weights**, not a recording of neurons:
- At every checkpoint the supervisor reads the saved `adapters.safetensors`. For each trained module (`q, k, v, o, gate, up, down`) in each trained layer it computes the Frobenius norm of the actual LoRA delta `‖scale · B·A‖_F` (`A` is `(in, rank)`, `B` is `(rank, out)`, so `(A @ B) * scale` is the true weight update). Node size and brightness encode that normalized norm.
- The graph layout follows the model architecture: one row per layer, seven modules per row; attention wiring `q→k→v→o`, MLP wiring `o→gate→up→down`, and vertical flow edges `down(layer L) → q(layer L+1)`. Edge brightness/width come from adjacent real norms. Pulses animate only when a new real log tick arrives during live training and freeze when stopped.
- **Confidence strip**: for a fixed held-out prompt (first validation user message) the app runs a real forward pass with the base model and with each probed adapter checkpoint, and shows the top-5 next-token probabilities for both. Probed steps: first, last, and evenly sampled checkpoints (all checkpoints when there are ≤6).
- Honesty label is always visible: *"Real signals: adapter weight change, next-token probabilities. Sampling: N of 24 layers, M of 168 modules. Not a literal brain."* plus the last-checkpoint timestamp.
- Everything is stored in `data/runs/<RUN_ID>/brain.json`, so opening a finished run replays real loss and brain snapshots from disk (snapshot scrubber between checkpoints).
- Rendering: Canvas 2D, capped at 30 fps, pauses when the tab is hidden or the Brain tab is not active, and honors `prefers-reduced-motion` (no pulses/sweeps, instant transitions).

### 4. Evaluation (`app/eval_worker.py`)
- Base vs. adapter (or fused) answers generated sequentially on this Mac with temperature and max tokens you choose; default prompts come from the run's held-out validation rows (never seen in training).
- Votes (base / adapter / tie) are stored in SQLite (`data/app.db`) and summarized as a win rate; a "blind" toggle hides which side is which while you judge.

### 5. Fuse, serve, chat (`app/api_proxy.py`, `static/js/views/export.js`, `static/js/views/tester.js`)
- **Fuse** runs `mlx_lm fuse` on the active checkpoint and writes a standalone model to `data/models/fused/<RUN_ID>`. Fused models appear in Playground and in Export & Serve source choices.
- **Serve** launches `mlx_lm.server` on an internal localhost port and puts a small FastAPI reverse proxy in front on **127.0.0.1:8080** (or the next free port). The proxy requires `Authorization: Bearer crk_…` (401 otherwise), accepts any requested model string, and reports the model id as `crucible` on `/v1/models` and in non-streaming chat responses. Works with curl, the OpenAI JS/Python SDKs, Postman, Open WebUI, or any OpenAI-compatible client.
- **Base-model serving**: choose any downloaded base model and start the API with zero training runs. Source choices are fused model, base + adapter, or base model only.
- **API Tester** (`POST /api/serve/probe`): the server side validates that the target host is `127.0.0.1`, `localhost` or `::1`, refuses anything else with 400 (SSRF guard), then performs a real non-streaming request and returns status, latency, parsed reply, JSON body and a request preview with the bearer key masked. The UI stores recent attempts in `localStorage` only.
- **Remove fused copy**: deletes `data/models/fused/<RUN_ID>` and the exported bundle zip/metadata for that run; the run, dataset, adapter, checkpoints and logs stay.
- **Chat** in the Playground streams tokens over Server-Sent Events (`/api/chat`), runs in a subprocess per request, and supports stopping mid-stream.

### 6. Proof & portable bundle (`app/bundle.py`)
- **Proof & artifacts** (Run screen, collapsible): exact trainer command reconstructed from run config; live artifact manifest (group, path, size, mtime, short SHA-256, recomputed on **Verify on disk**); timeline (created/started/finished/duration); dataset metadata and hash; raw trainer log head/tail samples; hard checks (run dir, config, adapter, metrics, log, train/valid rows, dataset hash, checkpoints, brain, fused match) and copyable reproduction commands. `all_ok` is true only when every hard check passes; fused staleness is reported separately.
- **Portable bundle** (`data/exports/crucible-<RUN_ID>-bundle.zip`): `mlx/` fused model (if present, `.safetensors` stored uncompressed), `adapter/` active adapter + config + checkpoint note, `checkpoints/` best-validation checkpoint when it differs from the active one, `data/` train/valid rows and dataset metadata, `training/` config, metrics, brain, raw trainer log, votes, `proof.json`, `reproduce.sh`, `mac/` serve + adapter + curl scripts, `gpu/` PEFT-converted adapter (`adapter_model.safetensors`, `adapter_config.json`, `CONVERSION.json`), `train_peft.py`, `merge_adapter.py`, `chat_peft.py`, `requirements.txt`, `RUN_ON_GPU.md`, plus root `README.md` and `MANIFEST.json` with size + SHA-256 for every file. `.cache/` and `.DS_Store` are excluded.
- **PEFT conversion**: MLX `lora_a [in, r]` → PEFT `lora_A.weight [r, in]`, MLX `lora_b [r, out]` → PEFT `lora_B.weight [out, r]`, float16, with `lora_alpha = 20 × rank` to match MLX's scale. Base-model mapping: `mlx-community/Qwen2.5-{0.5B,1.5B,3B}-Instruct-4bit` → `Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct`.

---

## Verify it

```bash
cd "/Users/naitik/Documents/Default Project/Crucible"

# 1) Unit tests: dataset validation/conversion, job state machine, brain delta math & verdicts,
#    train command builder, checkpoint val-loss pairing, PEFT conversion, proof builder, job restore
.venv/bin/python -m pytest tests/ -q
# -> 21 passed

# 2) Full acceptance smoke test (starts its own server if none is running)
.venv/bin/python scripts/smoke_test.py --no-spawn --cleanup
```

`scripts/smoke_test.py` drives the real HTTP API end to end: ensures the default 0.5B model is local (downloads it only if missing) → uploads `examples/sample-hardware-shop.jsonl` → preflight → starts a short training run → waits for completion → asserts real train/valid loss was logged and final loss < initial loss → asserts a non-empty `adapters.safetensors` → verifies `brain.json` has real snapshots with changing module Δ-norms and base-vs-adapter top-token probabilities that differ → verifies proof checks and manifest → switches the active checkpoint and back → evaluates two held-out prompts → refines the run (+10 iterations, linked to its parent) → fuses → starts the key-protected API → asserts 401 without the key → sends a real chat completion (model `"crucible"`) and checks the reply → probes the API through `/api/serve/probe` (200 valid key, 401 wrong/empty key, connection error offline, 400 non-loopback host) → downloads the portable bundle and checks MANIFEST, PEFT adapter, GPU/Mac scripts → removes the fused copy and confirms files are gone → serves a downloaded base model with zero runs → stops the API. `--cleanup` deletes only the runs and uploaded dataset the test created. Use `--no-spawn` against a server you already launched with `./run.sh`; `--port 7870` / `--url` targets another server.

Screenshots captured during verification live in `screenshots/` (all screens at 1280×800 and 1440×900, run loss/brain/confidence/checkpoint-stale/bundle, proof panel sections, API tester 200/401/empty/offline, export online/offline, playground chat, evaluate results, mobile 390×844 and tablet 768×1024, reduced motion).

---

## Project layout

```
Crucible/
├── run.sh                      # one-command launcher
├── requirements.txt
├── docs/
│   ├── Crucible-User-Guide.pdf # the PDF user guide (served at /guide)
│   └── guide.html              # print source used to build the PDF
├── app/
│   ├── main.py                 # FastAPI routes + static hosting + preflight
│   ├── config.py               # paths, catalog, Python/uv resolution
│   ├── db.py                   # SQLite store (datasets, runs, votes, active model)
│   ├── data_prep.py            # parse / validate / dedupe / tokenize / split
│   ├── jobs.py                 # single-active-job manager: download, train, probe, fuse, serve
│   ├── train_worker.py         # mlx_lm.lora wrapper emitting @@C@@ JSON events
│   ├── brain.py                # LoRA delta norms, verdict logic, snapshot helpers
│   ├── brain_probe.py          # real base/adapter next-token top-5 forward passes
│   ├── eval_worker.py          # base vs adapter generation
│   ├── chat_worker.py          # streaming chat child process
│   ├── api_proxy.py            # bearer-auth proxy in front of mlx_lm.server
│   └── bundle.py               # proof builder, PEFT conversion, portable bundle, Mac/GPU scripts
├── static/
│   ├── index.html
│   ├── styles.css              # Quiet Graphite design tokens & components
│   ├── fonts/                  # self-hosted IBM Plex Sans and JetBrains Mono
│   └── js/                     # app shell, API/UI/chart/brain modules, views/*
│                               # (home, models, playground, datasets, train, evaluate, export, tester, runs)
├── tests/test_backend.py       # 21 unit tests
├── scripts/smoke_test.py       # end-to-end acceptance test
├── examples/sample-hardware-shop.jsonl   # 167-row demo dataset
├── data/                       # created at runtime: app.db, models/, datasets/, runs/, adapters/, exports/
└── screenshots/                # verification captures
```

Runtime data stays inside `data/`: `data/app.db` (SQLite), `data/models/qwen2.5-0.5b-instruct-4bit`, `data/models/fused/<RUN>`, `data/datasets/*.jsonl`, `data/runs/<RUN>/{config.json, train.jsonl, valid.jsonl, metrics.json, brain.json, trainer.log, checkpoints/}`, `data/adapters/<RUN>/`, `data/exports/crucible-<RUN>-bundle.{zip,json}`.

---

## Honest limits

- **Small models only.** The catalog is Qwen2.5 Instruct 4-bit at 0.5B, 1.5B and 3B (you can also enter a custom Hugging Face MLX repo id). 0.5B–3B is the tested range; bigger models were not tried and will not fit comfortably on a 16 GB machine once training overhead is added. Custom repos must be MLX-compatible (safetensors + tokenizer).
- **SFT only.** Training is LoRA supervised fine-tuning on chat-style (prompt → completion) data. No full fine-tuning, no DPO/RLHF, no vision, no pretraining from scratch.
- **A small model on a small dataset still gives imperfect answers.** The bundled 0.5B model trained on 150 toy hardware-shop rows learns the tone, format and some facts, but can quote the wrong price or stock count for rows it saw rarely. Held-out evaluation on the 17 validation rows is correspondingly noisy. Use more varied rows and larger models when accuracy matters.
- **Single job at a time.** Download, train, brain probing, fuse and serve share one job slot; a second job is refused with a clear message instead of competing for memory. That means the API server must be stopped before refining or fusing. Chat and evaluation are separate short-lived subprocesses.
- **LoRA rank is selectable (8 / 16 / 32)**; default 8. `num_layers` selects the top `N` transformer layers (default 8 of 24; 0.5B) or all layers (24), so only those layers/modules appear in the brain graph (labeled explicitly, e.g. 56 of 168 modules for 8 layers of the 0.5B model, 168 of 168 for all layers). Deltas are norms of real weight changes, not per-neuron activations.
- **Next-token probabilities in the Brain tab** come from one fixed held-out prompt per run (first validation user message) and top-5 tokens only. They are real forward-pass outputs, but one prompt does not characterize the whole model.
- **Best validation checkpoint selection is empirical.** Validation loss is measured every `save_every` iterations, so a checkpoint is paired with the nearest validation point; a lower validation loss on 17 rows does not guarantee better chat answers. The showcase run kept the final adapter after side-by-side comparison.
- **The local API is localhost-only** (`127.0.0.1`) with a generated bearer key and no TLS. `mlx_lm.server` itself warns it is not hardened for production; do not expose the port to a network. Only one API server runs at a time. The API Tester can only reach loopback hosts (`127.0.0.1`, `localhost`, `::1`) by design.
- **Brain/replay probing adds time** to runs with many checkpoints because each probed checkpoint loads the base model + adapter for one forward pass. For long runs, probing is sampled (first, last, and up to six evenly spaced checkpoints).
- **The PEFT GPU adapter is math, not a hardware test.** Conversion from MLX LoRA format (transposed A/B matrices, float16, `lora_alpha = 20 × rank`) and the GPU/Mac scripts are structurally verified in unit tests and by reading the generated bundle, but **no NVIDIA GPU was available on the build machine**. The GPU training/merge/chat scripts were syntax-checked only and have not been executed on CUDA hardware. Applying a LoRA trained on a 4-bit MLX base to a bf16 Hugging Face base is an approximation; expect close-but-not-identical behavior. The `mlx/` fused model is Mac-only and will not load in standard `transformers`.
- **Fused copy vs adapter**: fusing bakes the *active* checkpoint into a standalone model. If you switch checkpoints afterwards, the fused folder is stale until you re-fuse; the UI and Proof say so. Removing the fused copy also removes the exported bundle zip.
- **Restart behavior**: jobs are in-process. If the Crucible server itself is killed mid-job, non-serve jobs are marked failed on next start (saved checkpoints are kept) and any stale `serve` job record is cleared (no orphan server); start the API again from Export & Serve. Reloading the browser page is safe — it re-attaches to running jobs by polling.
- **No GPU dashboard / no telemetry / no multi-user accounts.** One local user, one browser machine.

### Stretch goals — status

All stretch items were intentionally **skipped** so the acceptance-critical flow stays small and reliable:

| Stretch idea | Status | Where it would go |
| --- | --- | --- |
| DPO / preference tuning from feedback pairs | Skipped | Playground feedback is stored, but training only SFT. Would require a DPO-capable trainer (not in `mlx-lm 0.32.2`'s `lora` command). |
| Activation-capture neuron view | Skipped | Brain tab visualizes real LoRA weight deltas; capturing per-neuron activations would need hooks in the model forward pass. |
| GGUF export via `llama.cpp` (`mlx_lm fuse --export-gguf`) | Skipped | Export bundles the MLX fused model + PEFT adapter; no `llama.cpp` dependency or GGUF conversion pipeline is bundled. |
| Ollama import | Skipped | Serving uses `mlx_lm.server` behind Crucible's own proxy; no Ollama integration. |

---

## Troubleshooting

- **Port 7860 already in use** — `run.sh` refuses to start and tells you; stop the other process or set `CRUCIBLE_PORT=7870 ./run.sh` (the smoke test accepts `--port` / `--url`).
- **First download is slow** — 1.5B is ~1 GB and 3B ~2 GB over Hugging Face; the Models screen shows progress and logs, and the default 0.5B is already local.
- **Model download interrupted** — the job is marked failed with the error; press Download again. Partial files stay in the Hugging Face cache and are resumed.
- **Training refuses to start** — read the preflight plan card: it shows the exact blocker (dataset too small, model missing, RAM estimate too close to available memory, or another job is running).
- **Refine or Fuse is disabled** — a job is running. Stop the API server (or wait for training/fuse/download to finish); only one managed job runs at a time.
- **Fused model stale warning** — you changed the active checkpoint after fusing. Re-fuse from Export & Serve (or Run screen) to bake the selected checkpoint; or switch the checkpoint back.
- **API test fails** — check the Run card on the right: it shows whether the server is still loading or exited, with the log tail. Use the **API tester** page: a 401 means the key is wrong or missing, a connection error means the server is not listening on that port. If port 8080 was busy, the API uses the next free port and the Export screen shows the actual URL.
- **Tester refuses a URL** — only loopback targets (`127.0.0.1`, `localhost`, `::1`) are allowed. Use the port shown in Export & Serve.
- **PDF guide link** — the PDF is built at `docs/Crucible-User-Guide.pdf` and served at `/guide`. If the link returns 404, rebuild it or run `python3 scripts/build_guide.py`.
