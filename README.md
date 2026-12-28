# Crucible

Train your own small language model on your Mac. Crucible is a local AI-model lab for Apple Silicon: pick an open MLX model, prepare or generate training data, fine-tune a LoRA adapter with real loss curves, compare base vs. prompted base vs. trained answers, save feedback, and serve an OpenAI-compatible API on localhost.

> LLaMA-Factory targets NVIDIA GPUs. Mac support is limited and community-reported. Crucible is built for Apple Silicon first, using MLX.

- **Local by default, $0 for MLX work.** Training, testing, evaluation and serving run on this Mac with [MLX](https://github.com/ml-explore/mlx) and `mlx-lm`. The only internet use is downloading models/datasets from Hugging Face and an **optional, clearly labelled** Data Maker cloud call using your own API key (copy-prompt works offline).
- **No Docker, no Node build step.** Python 3.11 via `uv` + FastAPI backend; the UI is plain HTML/CSS/ES modules served by the same process.
- **No mock metrics.** Every loss point, validation score, adapter delta, next-token probability, API reply, HTTP status and score comes from real work on this machine. Time and memory in the run plan are labelled as estimates.
- **Simple data folder.** Everything lives in `~/.crucible` (change with `CRUCIBLE_DATA`). The app shows disk use and migrates old repo-local `data/` safely.

**Landing page:** [naitikp735-ui.github.io/crucible](https://naitikp735-ui.github.io/crucible/)

**User guide:** open the app and click **User guide** (or `http://127.0.0.1:7860/guide`). The source is [`docs/guide.html`](docs/guide.html), with a built PDF at [`docs/Crucible-User-Guide.pdf`](docs/Crucible-User-Guide.pdf).

---

## Install

Requirements: Apple Silicon Mac (arm64), macOS, internet for the first install and downloads.

```bash
curl -fsSL https://raw.githubusercontent.com/naitikp735-ui/crucible/main/install.sh | bash
crucible
```

The one-line installer:

- checks for Apple Silicon macOS;
- installs [`uv`](https://docs.astral.sh/uv/) if missing (and its own Python);
- downloads Crucible to `~/.local/share/crucible` (override with `CRUCIBLE_HOME`);
- creates a Python 3.11 environment and installs `requirements.txt`;
- links the `crucible` command in `~/.local/bin`;
- creates `~/.crucible` for data.

`crucible` starts the app on **http://127.0.0.1:7860** and opens the browser. If Crucible is already running there, it just opens it. Options: `crucible --no-open`, `crucible --port 7870` (or `CRUCIBLE_PORT=7870`), `CRUCIBLE_DATA=/path/to/data crucible`.

Installer or PATH issues: add `export PATH="$HOME/.local/bin:$PATH"` to your shell profile and open a new terminal.

### Run from a git checkout (development)

```bash
./run.sh
```

`run.sh` creates `.venv` with `uv` if needed, installs `requirements.txt` on first run, and starts the server on `127.0.0.1:7860`. `run.sh` does not download models or data; open Models to download one, and use the bundled sample dataset or upload your own.

---

## Screenshots

Real captures of the app (light/dark follow macOS; sidebar on the left, Run card on the right):

| | |
| --- | --- |
| ![Start here](screenshots/home-light.png) **Start here** — five real steps from model to API | ![Models](screenshots/models-dark.png) **Models** — fit labels, licence, size, custom HF repos, delete |
| ![Train](screenshots/train-light.png) **Train** — basics visible, Advanced closed, methods, help dots, live run plan | ![Run](screenshots/run-loss-dark.png) **Run** — real loss + smoothed line, checkpoints, refine, fuse, proof |
| ![Data](screenshots/datasets-hf-dark.png) **Data** — live Hugging Face search, columns, first rows, one-click import | ![Data Maker](screenshots/datamaker-dark.png) **Data Maker** — documents + examples → review before save |
| ![Test](screenshots/test-results-dark.png) **Test** — base vs base + system prompt vs trained, pass/fail marks, scores | ![Serve](screenshots/serve-keys-dark.png) **Serve** — multiple keys, per-key prompt and daily limit, logs |
| ![Playground](screenshots/playground-dark.png) **Playground** — streaming chat, thumbs-up and edit-answer feedback | ![Brain](screenshots/run-brain-dark.png) **Run → Brain** — real LoRA weight-delta norms and next-token probabilities |

---

## Demo: from documents to a tested, served model

1. **Install and start.** Run the installer above, then `crucible`. The browser opens **Start here**.
2. **Pick a model** on **Models**. Qwen2.5 0.5B Instruct (4-bit, ~0.28 GB) fits any Apple Silicon Mac and is the fastest first run. The card shows **Fits easily / Tight / Too big** based on this Mac's real RAM, plus size and licence. You can also download 1.5B, 3B or 7B, paste any Hugging Face MLX repo, or delete a local model.
3. **Add data** on **Data**:
   - upload JSONL/JSON/CSV (chat `messages`, `prompt`/`completion`, or mapped columns; system prompts and multi-turn conversations are kept; preference rows `prompt`/`chosen`/`rejected` are detected);
   - or search **Hugging Face**, preview columns and first rows, map prompt/completion/system columns and import in one click;
   - or use **Data Maker**: paste documents and ~10 example conversations, optionally call your own cloud API key (with a cost/privacy warning) or **Copy prompt** for any chat tool, then review, edit, delete and save.
   All data is validated, deduped, oversized rows are dropped after real tokenization, and it is split 90/10 into train/valid.
4. **Train** on **Train**. Basics are visible; **Advanced** is closed and holds LoRA rank, dropout, LR schedule, warmup, gradient accumulation, max sequence length, layers, save steps and seed. Each setting has a **?** help dot: what it does, a safe value, when to change. Press **Recommended** for safe defaults. Read the **Run plan**: usable rows, epochs → iterations, trainable %, memory estimate vs free RAM, time estimate, warnings, first-row preview with masked prompt vs trained completion, exact command preview. Press **Start training**.
5. **Watch the run** on **Run**. Real loss + validation + a smoothed line, time left, speed, memory, and a hidden-by-default log. The **Brain** tab shows real adapter weight-delta norms and real next-token probabilities. After training: switch checkpoints, refine from the latest weights, fuse, export a portable bundle, or verify **Proof & artifacts**.
6. **Test** on **Test**. Write or upload test questions (kept separate from training data), choose the run and an optional shared system prompt, then **Run comparison**. Mark each of the three answers Pass/Fail; scores and the highest score update from your real marks.
7. **Save feedback** in **Playground**. Thumbs-up an answer, or click **Edit answer** to rewrite it. Both appear in **Data → Feedback**, where you can review/delete them and export a new SFT training file or a preference dataset (`prompt`/`chosen`/`rejected`) for ORPO/DPO.
8. **Serve** on **Serve**. Choose a base model, base + adapter, or fused model; start the local API. Create several keys, each with its own saved system prompt and daily request limit, inspect request logs, and open the **unanswered questions** list. Use the **API tester** to send a real loopback request.

The bundled sample dataset (`examples/sample-hardware-shop.jsonl`, 167 rows) is available in the app; the repo does not pre-download models. First download uses your internet connection.

---

## What is inside

### Start here and Run card
Five-step state-driven checklist: **Models → Data → Train → Test → Serve**. Each step only marks done when real files/records exist. The persistent Run card shows the active job, download progress or API server status; on narrow windows it becomes a drawer behind the top-bar button. Light/dark follow the macOS setting; meaning is never conveyed by colour alone.

### Models
- Curated Qwen 2.5 Instruct 4-bit MLX catalog: **0.5B, 1.5B, 3B, 7B** — Apache 2.0, download size and parameter count shown.
- RAM fit heuristic: `need = size_gb × 2.0 + 2.5`; **Fits easily** if `need <= 50%` of installed RAM, **Tight** if `<= 85%`, otherwise **Too big** (shown with text labels and icons, not colour only).
- Any custom Hugging Face MLX repo id (safetensors + tokenizer), download with progress, set active, delete local model. Disk usage breakdown is shown here too.

### Data
- **Upload & saved**: JSONL/JSON/CSV; chat `messages` (multi-turn supported), `prompt`/`completion`, or arbitrary column mapping; optional `system` column. Validation report counts empty/invalid/duplicate/oversized rows; preview shows real rows, system prompts and multi-turn badges.
- **Hugging Face**: live search sorted by downloads; size, licence, tags; inspect columns + first rows; one-click import with column mapping, split, max rows and name.
- **Data Maker**: prompt asks for varied conversations including follow-ups, questions whose facts are missing from the documents, and off-topic refusals. Two paths: **Copy prompt** (offline; paste result back) or **own API key** (OpenAI / OpenRouter / Anthropic / custom OpenAI-compatible base URL). The cloud warning states that documents leave your Mac and cost provider tokens. The key is used for that request only and is never saved to the database, disk or logs (provider errors are redacted). Generated rows are parsed (JSONL/code fences tolerated) and go through a review table where you edit/delete before saving. Nothing is saved until you press Save.
- **Feedback**: thumbs-up and edited answers from Playground; delete individual rows; export as a new SFT dataset, or export edited pairs as a preference dataset.

### Train
- **Methods as plug-ins** (`app/methods.py`): all methods share one trainer entry point.

| Method | Status | Notes |
| --- | --- | --- |
| LoRA (SFT) | Available, recommended | Chat/CSV/multi-turn rows, `--mask-prompt`, real MLX training via `mlx-lm` |
| ORPO | Available via `mlx-lm-lora` | Preference rows `prompt`/`chosen`/`rejected`; no reference model copy |
| DPO | Available via `mlx-lm-lora` | Preference rows; uses a reference model copy and more memory |
| PPO | Locked — “Needs a rented GPU” | Shown in the same interface; not runnable in this build |
| KTO | Locked — “Needs a rented GPU” | Shown in the same interface; not runnable in this build |
| Full fine-tuning | Locked — “Needs a rented GPU” | Shown in the same interface; not runnable in this build |

  ORPO/DPO availability is checked at runtime; if `mlx-lm-lora` is missing the cards say so. Verified here with `mlx-lm 0.32.2` + `mlx-lm-lora 5.10.2` in the project `.venv` (requirements pin both).
- **Basics** visible: model, dataset, epochs, batch size, learning rate. **Advanced** closed by default: LoRA rank, dropout, LR schedule, warmup, gradient accumulation, max sequence length, LoRA layers, save steps, seed. Every setting has a **?** help dot with what it does, safe value and when to change (from `/api/state`).
- **Recommended** resets the form to safe defaults.
- **Run plan** refreshes as settings change: usable rows, split, epochs → iterations, trainable params/%, memory estimate, time estimate (refined from finished runs on that model when available), save spacing, adapter size, warnings, masked-vs-trained sample rows and the exact **command preview**. Start is disabled with a plain explanation when blocked.
- **Run screen**: live/recorded Loss (raw train loss, EMA smoothed line, validation points, tooltip, time left, speed, memory, iteration), hidden log console, Brain tab (real LoRA weight deltas per layer/module + real top-5 next-token probabilities), checkpoints (switch active, refine/continue from saved weights, fuse, portable bundle, Proof & artifacts with SHA-256 checks). NaN/Inf guard stops training and restores the last good checkpoint.
- **Loss chart smoothing** is visualization only; tooltips show raw, smoothed and validation values.

### Test
- Test sets are separate from training data: write questions (one per line; optional expected answer after a tab, or comma-separated) or upload `.txt`/`.csv`/`.jsonl`/`.json`. Saved sets can be edited and deleted.
- Comparison asks three arms on this Mac: **base**, **base + system prompt**, **trained** (base + active adapter + shared prompt). Uses the first 20 questions per run, up to 240 answer tokens, temperature 0/0.3/0.7.
- Pass/Fail marks are saved per run, test set, question and column; score cards show passed / marked / total and percentage; a tied highest score is marked. No automatic LLM judge — you grade.

### Serve
- Source: fused model, base + adapter, or base model only. OpenAI-compatible proxy on `127.0.0.1:8080` (or next free port) with bearer auth in front of `mlx_lm.server`; model id reported as `crucible`; works with `/v1/chat/completions` (streaming and JSON), `/v1/completions`, `/v1/models`.
- **Several API keys**: raw key shown once after creation, masked everywhere else; create/edit/delete.
- **Per-key system prompt**: injected or merged into chat completion requests by the proxy.
- **Per-key daily limit**: 0 = unlimited; over the limit returns HTTP 429.
- **Request logs**: key, prompt, reply, status, latency, time; filter by key; clear; mark/unmark unanswered.
- **Unanswered list**: automatically flags “I don't know”/refusal-style replies, plus manual marks; collected for adding to data.
- **API tester**: real loopback request with status, latency, reply, JSON and masked request preview; refuses non-loopback hosts; shows real 401s and offline errors.
- **Fuse & portable bundle**: `mlx_lm fuse` into `models/fused/<RUN>` with stale-checkpoint warning; bundle contains fused model (if present), active adapter, best checkpoint, data, config, metrics, brain, log, proof, reproduction scripts, Mac serve scripts, PEFT-converted adapter and CUDA scripts. The PEFT/CUDA scripts are math/structure verified only — no NVIDIA GPU was available to run them.

---

## Data folder, migration and disk use

Default: `~/.crucible` (override with `CRUCIBLE_DATA=/path`).

```
~/.crucible/
├── app.db        # SQLite: datasets, runs, votes, API keys, request logs, test sets, marks, feedback
├── models/       # downloaded base models; models/fused/<RUN>/ fused models
├── datasets/     # saved datasets as JSONL
├── runs/<RUN>/   # config, train/valid rows, metrics.json, brain.json, trainer.log, checkpoints/
├── adapters/     # active LoRA adapter per run
└── exports/      # portable bundle zips + metadata
```

- **Disk use** is shown live in the sidebar footer (total + free space), on the Models screen (per-folder breakdown), and via `/api/state` → `disk`.
- **Migration**: if the old repo-local `data/` folder still has entries and `CRUCIBLE_DATA` is not set, first start moves/merges them into `~/.crucible` entry by entry, leaves non-empty conflicts in place, and rewrites run paths in an existing database. Nothing is deleted on failure. This repo's own migration has already been run.
- **Start clean**: stop Crucible and remove `~/.crucible` (or move it aside). To keep downloaded models, delete only `app.db` and the run/adapter/fused/dataset/export folders you don't need.

---

## Verify it

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python scripts/smoke_test.py --no-spawn --cleanup
```

- `tests/test_backend.py` — unit tests for data parsing, system prompt preservation, multi-turn and preference rows, Data Maker prompt/parse, LoRA delta math and verdicts, job state, train commands, PEFT conversion, proof builder, API keys + proxy prompt merge + daily limit 429, test sets/marks, feedback export, request logs/unanswered, model fit labels.
- `scripts/smoke_test.py` — end-to-end against a live server (starts its own if none; `--no-spawn` uses the one on port 7860): upload sample dataset → preflight → real MLX LoRA training → loss/brain/proof checks → checkpoint switch → base vs adapter evaluation → refine → fuse → key-protected API 401/200 → API tester probes (valid/wrong/empty/offline/non-loopback) → portable bundle + PEFT inspection → remove fused copy → serve base model → stop.
- CLI/install checks: `bash -n install.sh`, `.venv/bin/python -m app.cli --help`, `curl -s http://127.0.0.1:7860/guide -o /dev/null -w '%{http_code} %{content_type}\n'`.

Real-app screenshots are in [`screenshots/`](screenshots/).

---

## Honest limits

- **Small models.** Catalog is Qwen2.5 Instruct 4-bit 0.5B–7B (plus custom MLX repos). 0.5B is fast but often wrong; on a 167-row toy dataset it can score worse than the prompted base model, as the Test screenshot shows. 7B is Tight/Too big depending on RAM; fit labels use installed RAM, not live free memory, and are labelled as estimates. Custom repos depend on MLX-LM support.
- **Training methods.** SFT, ORPO and DPO work locally through MLX / `mlx-lm-lora`. **PPO, KTO and full fine-tuning are not built** — they appear locked as “Needs a rented GPU”; no rented-GPU engine exists in this repo. No RLHF, vision or pretraining from scratch.
- **One cloud exception, always labelled.** Data Maker can optionally send your documents to a cloud provider using your own key, with a cost/privacy warning; that path is not local. The key is request-only and not stored/logged. **Copy prompt** keeps documents on your Mac. Everything else (training, testing, evaluation, serving, chat) calls no external API; only model/dataset downloads use Hugging Face.
- **Single managed job.** Download, train, probe, fuse and serve share one job slot; start API serving only when nothing else is running. Test comparison, evaluation and Playground chat run as short-lived subprocesses.
- **Test scores are human marks.** Pass/fail is your judgment stored in SQLite; no external grading model is called. Comparisons use the first 20 questions per test set.
- **Local API only.** `127.0.0.1`, no TLS, single local user, API keys stored plaintext in local SQLite (only masked in the UI/API listings). Do not expose port 8080 to a network or treat it as multi-tenant.
- **PEFT/CUDA export not hardware-tested.** Conversion MLX → PEFT is unit-tested and structurally verified, but the generated NVIDIA training/merge/chat scripts were not executed on a CUDA GPU. The fused MLX model is Mac-only.
- **Restart behavior.** Jobs are in-process. If the Crucible server is killed mid-job, non-serve jobs are marked failed on next start (checkpoints stay on disk) and stale serve records are cleared; restart the API from Serve.
- **No telemetry, no accounts, no Docker.** Not built: GGUF export, Ollama import, activation-capture neuron view, multi-user hosting.

### Stretch / later items — status

| Item | Status |
| --- | --- |
| DPO / ORPO preference tuning | **Built and working** via `mlx-lm-lora` plug-in; use preference rows from edited feedback or upload |
| PPO, KTO, full fine-tuning | **Locked** in the training UI as “Needs a rented GPU” (not built) |
| Activation-capture neuron view | Not built — Brain shows real LoRA weight-delta norms instead |
| GGUF export via `llama.cpp` | Not built |
| Ollama import | Not built (Serve uses `mlx_lm.server` behind Crucible's proxy) |

---

## How Crucible compares

> LLaMA-Factory targets NVIDIA GPUs. Mac support is limited and community-reported. Crucible is built for Apple Silicon first, using MLX.

Crucible is much smaller in scope than LLaMA-Factory: it targets Apple Silicon Macs with MLX, keeps one local workflow (Models → Data → Train → Test → Serve), and intentionally locks heavy GPU-oriented methods instead of pretending they run. It is not a drop-in replacement for multi-GPU training or the full LLaMA-Factory method list.

---

## Project layout

```
Crucible/
├── install.sh                  # one-line installer: uv + code + deps + `crucible` command
├── run.sh                      # dev launcher (repo checkout)
├── bin/crucible                # `crucible` command wrapper
├── requirements.txt
├── app/
│   ├── cli.py                  # start server, pick port, open browser
│   ├── main.py                 # FastAPI routes, preflight, HF, Data Maker, test sets, serve, guide
│   ├── config.py               # ~/.crucible paths, migration, catalog, help text, disk usage
│   ├── db.py                   # SQLite store: datasets, runs, votes, keys, logs, test sets, feedback
│   ├── data_prep.py            # parse/validate/dedupe/tokenize/split, multi-turn & preference, Data Maker
│   ├── jobs.py                 # job manager: download, HF search/train/probe/fuse/serve
│   ├── methods.py              # training method plug-ins and locked reasons
│   ├── train_worker.py         # mlx-lm SFT + mlx-lm-lora ORPO/DPO child process
│   ├── brain.py / brain_probe.py / eval_worker.py / chat_worker.py
│   ├── api_proxy.py            # key auth, prompt injection, daily limits, request logs
│   └── bundle.py               # proof builder, PEFT conversion, portable bundle
├── static/                     # index.html, styles.css, fonts/, js/ (+ views/*)
├── docs/
│   ├── index.html              # GitHub Pages landing page
│   ├── guide.html              # user guide source
│   └── Crucible-User-Guide.pdf # rendered guide served at /guide
├── screenshots/                # real captures of the current UI
├── scripts/smoke_test.py       # end-to-end acceptance test
├── examples/sample-hardware-shop.jsonl
├── tests/test_backend.py
└── LICENSE                     # MIT (app code; Qwen models are Apache 2.0)
```

---

## Troubleshooting

- **`crucible` not found** — `export PATH="$HOME/.local/bin:$PATH"` and open a new terminal.
- **Port 7860 busy** — `crucible --port 7870`; if Crucible already answers `/api/health` on that port it opens the existing instance.
- **Start training disabled** — read the Run plan blocker (missing model, dataset too small, memory estimate too high, or another job running). Stop the API server or wait for the active job.
- **ORPO/DPO card shows install hint** — dependencies are incomplete; run `uv pip install --python .venv/bin/python -r requirements.txt` (or re-run install) and restart.
- **Data Maker cloud failure** — check provider/model/key/base URL; the key is not saved, re-enter it next time. Use Copy prompt to stay offline.
- **API 401 / 429** — 401 is a wrong or missing bearer key; 429 means that key reached its daily limit (raise it or wait for tomorrow, local date).
- **Fused copy stale** — active checkpoint changed after fusing; re-fuse or switch back.
- **Guide/PDF** — `/guide` serves `docs/Crucible-User-Guide.pdf` (or `docs/guide.html` if the PDF is absent). Rebuild the PDF from `docs/guide.html` with Chromium `page.pdf()` if you edit the guide.
- **Start fresh** — stop Crucible, move or remove `~/.crucible` (models included) or delete just `app.db` + the run folders.
