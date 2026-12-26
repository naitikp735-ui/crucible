"""Crucible backend: FastAPI app for models, datasets, runs, training, brain, evaluate, fuse, serve, chat."""
import asyncio
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import brain, config, data_prep, jobs
from .db import Store
from .jobs import JobConflict, JobManager, read_json, strip_ansi

store = Store()
manager = JobManager(store)
app = FastAPI(title="Crucible", docs_url=None, redoc_url=None, openapi_url=None)

EVENT_PREFIX = "@@C@@ "


# ---------- helpers ----------

def _bad(msg: str):
    raise HTTPException(status_code=400, detail=msg)


def _conflict(msg: str):
    raise HTTPException(status_code=409, detail=msg)


def _load_tokenizer(model_path: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_path))


def _estimate_trainable(model_path: Path, num_layers: int):
    cfg = read_json(model_path / "config.json", {}) or {}
    h = int(cfg.get("hidden_size", 0))
    inter = int(cfg.get("intermediate_size", 0))
    nh = int(cfg.get("num_attention_heads", 0))
    nkv = int(cfg.get("num_key_value_heads", nh))
    layers = int(cfg.get("num_hidden_layers", 0))
    vocab = int(cfg.get("vocab_size", 0))
    head_dim = int(cfg.get("head_dim") or (h // nh if nh else 0))
    rank = 8
    trained = min(num_layers, layers)
    per_layer_lora = rank * (
        (h + nh * head_dim) + (h + nkv * head_dim) * 2 + (nh * head_dim + h)
        + (h + inter) * 2 + (inter + h)
    )
    trainable = trained * per_layer_lora
    q = h * (nh * head_dim)
    k = h * (nkv * head_dim)
    v = h * (nkv * head_dim)
    o = (nh * head_dim) * h
    gate = h * inter
    up = h * inter
    down = inter * h
    base_layer = q + k + v + o + gate + up + down + 2 * h
    embed = vocab * h
    total = embed + layers * base_layer + h + (0 if cfg.get("tie_word_embeddings", True) else embed)
    pct = (trainable * 100.0 / total) if total else 0.0
    return {"trainable": int(trainable), "total_m": round(total / 1e6, 3),
            "pct": round(pct, 3), "layers": layers, "trained_layers": trained,
            "rank": rank, "estimated": True}


def _estimate_ram(model_path: Path, layers: int, batch_size: int, max_seq_length: int):
    weights_gb = jobs.dir_size_bytes(model_path) / 1e9
    est = weights_gb * 1.25 + 0.45 + 0.25 * batch_size * (max_seq_length / 512.0) * (max(layers, 1) / 24.0)
    vm = psutil.virtual_memory()
    return {"weights_gb": round(weights_gb, 2), "estimated_gb": round(est, 2),
            "available_gb": round(vm.available / 1e9, 2),
            "total_gb": round(vm.total / 1e9, 2)}


def _preflight(payload: Dict[str, Any]):
    model_slug = str(payload.get("model") or "").strip()
    if not model_slug:
        _bad("Pick a model first")
    model_path = jobs.model_path_for_slug(model_slug)
    if not jobs.is_model_downloaded(model_slug):
        _bad(f"Model '{model_slug}' is not downloaded yet. Download it in Models first.")
    dataset_id = str(payload.get("dataset_id") or "").strip()
    ds = store.get_dataset(dataset_id) if dataset_id else None
    if not ds:
        _bad("Pick a dataset first")
    try:
        iters = int(payload.get("iters", 60))
        lr = float(payload.get("learning_rate", 1e-4))
        max_seq = int(payload.get("max_seq_length", 512))
        batch = int(payload.get("batch_size", 1))
        layers_total = jobs.model_layers(model_path) or 24
        num_layers = int(payload.get("num_layers", min(8, layers_total)))
    except (TypeError, ValueError):
        _bad("iters, learning_rate, num_layers, batch_size and max_seq_length must be numbers")
    if not (5 <= iters <= 500):
        _bad("iters must be between 5 and 500")
    if not (1e-6 <= lr <= 1e-2):
        _bad("learning rate must be between 1e-6 and 1e-2")
    if not (1 <= num_layers <= layers_total):
        _bad(f"LoRA layers must be between 1 and {layers_total} for this model")
    if not (1 <= batch <= 8):
        _bad("batch size must be between 1 and 8")
    if not (128 <= max_seq <= 2048):
        _bad("max seq length must be between 128 and 2048")

    examples = store.load_dataset_examples(dataset_id)
    try:
        tokenizer = _load_tokenizer(model_path)
    except Exception as e:
        _bad(f"Could not load tokenizer for {model_slug}: {e}")
    plan = data_prep.plan_dataset(examples, tokenizer, max_seq)
    stats = plan["stats"]
    train_rows = stats["train_rows"]
    epochs = iters / max(train_rows / batch, 1e-9) if train_rows else 0.0
    warnings: List[str] = []
    if stats["used"] < 10:
        warnings.append(f"Small dataset: only {stats['used']} usable rows — expect weak, narrow results.")
    if stats["oversized"] > 0:
        warnings.append(f"{stats['oversized']} row(s) exceed {max_seq} tokens and will be dropped.")
    if train_rows and epochs < 1:
        warnings.append(f"Less than one epoch ({epochs:.2f}): each training row is seen less than once.")
    if iters > 200:
        warnings.append("Long run: brain snapshots are sampled and this may take several minutes.")

    trainable = _estimate_trainable(model_path, num_layers)
    ram = _estimate_ram(model_path, trainable["layers"], batch, max_seq)
    blocker = None
    if stats["used"] < 2 or stats["valid_rows"] < 1:
        blocker = "Dataset needs at least 2 usable rows (after filtering) to train and validate."
    elif ram["estimated_gb"] > ram["available_gb"] * 0.85:
        blocker = (f"Estimated RAM {ram['estimated_gb']} GB is too close to available "
                   f"{ram['available_gb']} GB. Lower batch size or seq length, or free memory.")
    elif manager.is_busy():
        blocker = manager.busy_reason()

    save_every = 10 if iters <= 60 else 20
    steps_per_report = max(1, min(5, iters // 10 or 1))
    steps_per_eval = save_every
    cfg = {
        "iters": iters, "learning_rate": lr, "num_layers": num_layers,
        "batch_size": batch, "max_seq_length": max_seq,
        "save_every": save_every, "steps_per_report": steps_per_report,
        "steps_per_eval": steps_per_eval,
    }
    return {
        "can_start": blocker is None, "blocker": blocker,
        "stats": stats, "samples": plan["samples"],
        "epochs": round(epochs, 2), "trainable": trainable, "ram": ram,
        "warnings": warnings, "config": cfg,
        "model": {"slug": model_slug, "label": _model_label(model_slug)},
        "dataset": {"id": dataset_id, "name": ds["name"]},
        "_plan": plan,
    }


def _model_label(slug):
    for c in config.CATALOG:
        if c["slug"] == slug:
            return c["label"]
    reg = jobs.load_registry()
    if slug in reg and reg[slug].get("label"):
        return reg[slug]["label"]
    if slug.startswith("fused--"):
        return f"Fused {slug[len('fused--'):]}"
    return slug


def _resolve_chat_model(model):
    if not isinstance(model, dict):
        _bad("model must be an object like {kind:'model', ref:'<slug>'}")
    kind, ref = model.get("kind"), str(model.get("ref") or "")
    if kind == "model":
        if not jobs.is_model_downloaded(ref):
            _bad(f"Model '{ref}' is not downloaded")
        return str(jobs.model_path_for_slug(ref)), None
    if kind == "run":
        run = store.get_run(ref)
        if not run:
            _bad(f"Unknown run {ref}")
        if not (Path(run["adapter_path"]) / "adapters.safetensors").exists():
            _bad(f"{ref} has no adapter yet")
        return run["model_path"], run["adapter_path"]
    if kind == "fused":
        run = store.get_run(ref)
        if not run or not run.get("fused_path") or not Path(run["fused_path"]).exists():
            _bad(f"No fused model for {ref}")
        return run["fused_path"], None
    _bad("model.kind must be 'model', 'run' or 'fused'")


def _clean_messages(messages):
    if not isinstance(messages, list) or not messages:
        _bad("messages must be a non-empty list")
    out = []
    for m in messages[-24:]:
        if not isinstance(m, dict):
            _bad("each message must be an object")
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        if role not in ("user", "assistant", "system"):
            _bad("message role must be user, assistant or system")
        if not content:
            continue
        out.append({"role": role, "content": content[:8000]})
    if not any(m["role"] == "user" for m in out):
        _bad("messages need at least one user message")
    return out


# ---------- core ----------

@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/state")
def state():
    models, fused = jobs.models_payload(store)
    runs = []
    for r in store.list_runs():
        m = read_json(Path(r["run_dir"]) / "metrics.json", {}) or {}
        train_preview = (m.get("train") or [])[-48:]
        runs.append({
            "metrics": {"train": train_preview},
            "id": r["id"], "seq": r["seq"], "model_slug": r["model_slug"],
            "dataset_id": r["dataset_id"], "dataset_name": r["dataset_name"],
            "iters": r["iters"], "status": r["status"], "error": r["error"],
            "created_at": r["created_at"], "started_at": r["started_at"],
            "finished_at": r["finished_at"], "duration_s": r["duration_s"],
            "initial_train_loss": r["initial_train_loss"], "final_train_loss": r["final_train_loss"],
            "initial_val_loss": r["initial_val_loss"], "final_val_loss": r["final_val_loss"],
            "verdict": r["verdict"], "fused_path": r["fused_path"],
            "adapter_path": r["adapter_path"], "run_dir": r["run_dir"],
        })
    downloaded = [m for m in models if m["downloaded"]]
    default = next((m["slug"] for m in downloaded if m.get("default")), None) or (
        downloaded[0]["slug"] if downloaded else None)
    return {
        "system": jobs.system_info(),
        "job": manager.snapshot(),
        "serve": manager.serve_public(),
        "models": models,
        "fused": fused,
        "datasets": store.list_datasets(),
        "runs": runs,
        "default_model": default,
        "catalog": [{"slug": c["slug"], "label": c["label"], "params": c["params"]} for c in config.CATALOG],
    }


# ---------- models ----------

@app.post("/api/models/download")
async def models_download(request: Request):
    body = await request.json()
    repo = str(body.get("repo") or "").strip()
    meta = {k: body.get(k) for k in ("label", "params", "quant", "size_gb", "slug") if body.get(k) is not None}
    try:
        return manager.start_download(repo, meta)
    except JobConflict as e:
        _conflict(str(e))
    except ValueError as e:
        _bad(str(e))


# ---------- datasets ----------

@app.get("/api/datasets")
def datasets_list():
    return {"datasets": store.list_datasets()}


@app.get("/api/datasets/{dataset_id}")
def dataset_detail(dataset_id: str):
    ds = store.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(404, "dataset not found")
    try:
        examples = store.load_dataset_examples(dataset_id)
    except Exception:
        examples = []
    preview = []
    for e in examples[:25]:
        first_user = next((m["content"] for m in e["messages"] if m["role"] == "user"), "")
        first_asst = next((m["content"] for m in e["messages"] if m["role"] == "assistant"), "")
        preview.append({"prompt": first_user, "completion": first_asst})
    return {**ds, "preview": preview}


@app.post("/api/datasets")
async def dataset_upload(request: Request):
    body = await request.json()
    content = body.get("content")
    if not isinstance(content, str) or not content.strip():
        _bad("File is empty")
    if len(content.encode("utf-8")) > 5 * 1024 * 1024:
        _bad("File too large (max 5 MB)")
    filename = str(body.get("filename") or "dataset.jsonl")
    name = str(body.get("name") or Path(filename).stem).strip()[:80] or "dataset"
    try:
        ds = store.add_dataset(name, filename, content,
                               prompt_col=body.get("prompt_col"), completion_col=body.get("completion_col"))
    except ValueError as e:
        _bad(str(e))
    return ds


@app.delete("/api/datasets/{dataset_id}")
def dataset_delete(dataset_id: str):
    try:
        ok = store.delete_dataset(dataset_id)
    except ValueError as e:
        _bad(str(e))
    if not ok:
        raise HTTPException(404, "dataset not found")
    return {"ok": True}


# ---------- train / runs ----------

@app.post("/api/train/preflight")
async def train_preflight(request: Request):
    body = await request.json()
    plan = _preflight(body)
    plan.pop("_plan", None)
    return plan


def _create_and_start_run(body, plan, extra_cfg=None):
    cfg = plan["config"]
    dataset_id = body["dataset_id"]
    model_slug = body["model"]
    model_path = jobs.model_path_for_slug(model_slug)
    seq, run_id = store.next_run_id()
    run_dir = config.RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = config.ADAPTERS / run_id
    adapter_path.mkdir(parents=True, exist_ok=True)
    p = plan["_plan"]
    train_rows, valid_rows = p["train"], p["valid"]
    with open(run_dir / "train.jsonl", "w") as f:
        for e in train_rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(run_dir / "valid.jsonl", "w") as f:
        for e in valid_rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    probe = next((m["content"] for m in valid_rows[0]["messages"] if m["role"] == "user"), "")
    ds_file = store.dataset_path(dataset_id)
    ds_hash = hashlib.sha256(ds_file.read_bytes()).hexdigest()[:16] if ds_file.exists() else ""
    full_cfg = {**cfg, "rank": 8, "dataset_hash": ds_hash,
                "train_rows": len(train_rows), "valid_rows": len(valid_rows),
                "oversized_dropped": plan["stats"]["oversized"]}
    if extra_cfg:
        full_cfg.update(extra_cfg)
    (run_dir / "config.json").write_text(json.dumps(full_cfg, indent=2))
    run = store.create_run(model_slug, model_path, dataset_id,
                           plan["dataset"]["name"], full_cfg, run_dir, adapter_path, probe)
    try:
        manager.start_train(run["id"])
    except JobConflict as e:
        store.update_run(run["id"], status="failed", error=str(e))
        _conflict(str(e))
    return store.get_run(run["id"])


@app.post("/api/train/start")
async def train_start(request: Request):
    body = await request.json()
    plan = _preflight(body)
    if not plan["can_start"]:
        _bad(plan["blocker"] or "Cannot start training")
    return {"run": _create_and_start_run(body, plan)}


def _run_detail(run):
    run_dir = Path(run["run_dir"])
    metrics = read_json(run_dir / "metrics.json", {"train": [], "valid": [], "logs": []}) or {}
    brain_data = read_json(run_dir / "brain.json", {}) or {}
    adapter_dir = Path(run["adapter_path"])
    ckpt_dir = run_dir / "checkpoints"
    ckpts = sorted(p.name for p in ckpt_dir.glob("step_*.safetensors")) if ckpt_dir.exists() else []
    return {
        **run,
        "metrics": metrics,
        "brain_meta": {
            "probe_prompt": brain_data.get("probe_prompt"),
            "layers": brain_data.get("layers"),
            "trained_layers": brain_data.get("trained_layers"),
            "modules": brain_data.get("modules"),
            "total_modules": brain_data.get("total_modules"),
            "trained_modules": brain_data.get("trained_modules"),
            "snapshots": len(brain_data.get("snapshots") or []),
            "probe_steps": brain_data.get("snapshot_probe_steps") or [],
            "has_base_probs": bool(brain_data.get("base_probs")),
            "last_snapshot_ts": (brain_data.get("snapshots") or [{}])[-1].get("ts"),
        },
        "adapter_exists": (adapter_dir / "adapters.safetensors").exists(),
        "checkpoints": ckpts,
        "fused_exists": bool(run.get("fused_path") and Path(run["fused_path"]).exists()),
    }


@app.get("/api/runs")
def runs_list():
    return {"runs": [store.get_run(r["id"]) for r in store.list_runs()]}


@app.get("/api/runs/{run_id}")
def run_get(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return _run_detail(run)


@app.get("/api/runs/{run_id}/brain")
def run_brain(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    data = read_json(Path(run["run_dir"]) / "brain.json", {}) or {}
    data["run_id"] = run_id
    data["status"] = run["status"]
    data["adapter_exists"] = (Path(run["adapter_path"]) / "adapters.safetensors").exists()
    return data


@app.get("/api/runs/{run_id}/valid")
def run_valid(run_id: str, limit: int = 5):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    p = Path(run["run_dir"]) / "valid.jsonl"
    rows = []
    if p.exists():
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            prompt = next((m["content"] for m in e.get("messages", []) if m["role"] == "user"), "")
            ref = next((m["content"] for m in e.get("messages", []) if m["role"] == "assistant"), "")
            if prompt:
                rows.append({"prompt": prompt, "reference": ref})
            if len(rows) >= max(1, min(limit, 20)):
                break
    return {"valid": rows}


@app.delete("/api/runs/{run_id}")
def run_delete(run_id: str):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    job = manager.snapshot() or {}
    if job.get("status") == "running" and (job.get("ref") == run_id or run_id in str(job.get("ref"))):
        _conflict("Stop the active job for this run before deleting it")
    serve = manager.serve_public()
    if serve and serve.get("ref") == run_id:
        _conflict("Stop the API server before deleting this run")
    store.delete_run(run_id)
    for p in (Path(run["run_dir"]), Path(run["adapter_path"])):
        shutil.rmtree(p, ignore_errors=True)
    if run.get("fused_path"):
        shutil.rmtree(Path(run["fused_path"]), ignore_errors=True)
    return {"ok": True}


@app.post("/api/runs/{run_id}/fuse")
def run_fuse(run_id: str):
    try:
        return manager.start_fuse(run_id)
    except JobConflict as e:
        _conflict(str(e))
    except ValueError as e:
        _bad(str(e))


@app.post("/api/runs/{run_id}/resume")
async def run_resume(run_id: str):
    """Start a continuation run from the latest saved checkpoint of this run."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    adapter_dir = Path(run["adapter_path"])
    ckpts = []
    for p in adapter_dir.glob("*_adapters.safetensors"):
        m = re.match(r"(\d+)_adapters\.safetensors$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        _bad(f"{run_id} has no saved checkpoint to resume from")
    ckpts.sort()
    step, latest = ckpts[-1]
    cfg = run["config"]
    body = {
        "model": run["model_slug"], "dataset_id": run["dataset_id"],
        "iters": cfg["iters"], "learning_rate": cfg["learning_rate"],
        "num_layers": cfg["num_layers"], "batch_size": cfg["batch_size"],
        "max_seq_length": cfg["max_seq_length"],
    }
    plan = _preflight(body)
    if not plan["can_start"]:
        _bad(plan["blocker"] or "Cannot start training")
    new_run = _create_and_start_run(body, plan, extra_cfg={
        "resume_adapter_file": str(latest),
        "resumed_from": run_id, "resumed_from_step": step,
    })
    return {"run": new_run}


@app.post("/api/job/stop")
def job_stop():
    stopped = manager.request_stop()
    return {"stopped": stopped, "job": manager.snapshot()}


# ---------- evaluate / votes ----------

@app.post("/api/evaluate")
async def evaluate(request: Request):
    body = await request.json()
    run_id = str(body.get("run_id") or "")
    run = store.get_run(run_id)
    if not run:
        _bad("Pick a trained run to evaluate")
    adapter_dir = Path(run["adapter_path"])
    if not (adapter_dir / "adapters.safetensors").exists():
        _bad(f"{run_id} has no trained adapter yet")
    prompts = body.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        _bad("Provide at least one prompt")
    prompts = [str(p).strip() for p in prompts if str(p).strip()][:10]
    if not prompts:
        _bad("Provide at least one prompt")
    max_tokens = int(body.get("max_tokens") or 160)
    temperature = float(body.get("temperature") or 0.0)
    cmd = [config.PYTHON, "-m", "app.eval_worker", "--model", run["model_path"],
           "--adapter-path", str(adapter_dir), "--prompts", json.dumps(prompts),
           "--max-tokens", str(max(32, min(max_tokens, 400))), "--temperature", str(temperature)]
    try:
        r = subprocess.run(cmd, cwd=str(config.ROOT), capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        _bad("Evaluation timed out")
    result = None
    for line in r.stdout.splitlines():
        if line.startswith(EVENT_PREFIX):
            try:
                ev = json.loads(line[len(EVENT_PREFIX):])
            except Exception:
                continue
            if ev.get("event") == "done":
                result = ev
            elif ev.get("event") == "error":
                _bad(ev.get("error") or "evaluation failed")
    if not result:
        tail = strip_ansi((r.stderr or "").strip().splitlines()[-1] if (r.stderr or "").strip() else "")
        _bad("Evaluation failed" + (f": {tail}" if tail else ""))
    base, adapter = result.get("base") or [], result.get("adapter") or []
    return {"run_id": run_id, "results": [
        {"prompt": p, "base": base[i] if i < len(base) else "",
         "adapter": adapter[i] if i < len(adapter) else ""} for i, p in enumerate(prompts)],
        "identical": [bool(i < len(base) and i < len(adapter) and base[i].strip() == adapter[i].strip())
                      for i in range(len(prompts))]}


@app.post("/api/votes")
async def vote_add(request: Request):
    body = await request.json()
    run_id = str(body.get("run_id") or "")
    if not store.get_run(run_id):
        _bad("unknown run")
    winner = str(body.get("winner") or "")
    try:
        summary = store.add_vote(run_id, str(body.get("prompt") or ""), str(body.get("base_text") or ""),
                                 str(body.get("adapter_text") or ""), winner)
    except ValueError as e:
        _bad(str(e))
    return {"summary": summary, "votes": store.list_votes(run_id)}


@app.get("/api/votes/{run_id}")
def votes_get(run_id: str):
    return {"summary": store.vote_summary(run_id), "votes": store.list_votes(run_id)}


# ---------- chat ----------

@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    model_path, adapter_path = _resolve_chat_model(body.get("model"))
    messages = _clean_messages(body.get("messages"))
    temperature = float(body.get("temperature", 0.7))
    temperature = max(0.0, min(2.0, temperature))
    max_tokens = int(body.get("max_tokens", 400))
    max_tokens = max(16, min(1200, max_tokens))
    cmd = [config.PYTHON, "-m", "app.chat_worker", "--model", model_path,
           "--messages", json.dumps(messages), "--max-tokens", str(max_tokens),
           "--temperature", str(temperature)]
    if adapter_path:
        cmd += ["--adapter-path", adapter_path]
    proc = subprocess.Popen(cmd, cwd=str(config.ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1)

    def stream():
        try:
            for line in proc.stdout:
                if line.startswith(EVENT_PREFIX):
                    try:
                        ev = json.loads(line[len(EVENT_PREFIX):])
                    except Exception:
                        continue
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            proc.wait(timeout=10)
            rc = proc.returncode
            if rc != 0:
                err = ""
                try:
                    err = strip_ansi((proc.stderr.read() or "").strip().splitlines()[-1])
                except Exception:
                    pass
                yield "data: " + json.dumps({"event": "error", "error": err or f"model process exited ({rc})"}) + "\n\n"
        except GeneratorExit:
            try:
                proc.terminate()
            except Exception:
                pass
            raise
        finally:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------- serve ----------

@app.post("/api/serve/start")
async def serve_start(request: Request):
    body = await request.json()
    kind = str(body.get("source_kind") or "")
    ref = str(body.get("ref") or "")
    try:
        return manager.start_serve(kind, ref)
    except JobConflict as e:
        _conflict(str(e))
    except ValueError as e:
        _bad(str(e))


@app.post("/api/serve/stop")
def serve_stop():
    stopped = manager.stop_serve()
    return {"stopped": stopped, "serve": manager.serve_public()}


@app.post("/api/serve/test")
async def serve_test():
    """Send one chat request through the running key-protected local API."""
    serve = manager.serve_public()
    if not serve:
        _bad("API server is not running")
    payload = {
        "model": "crucible",
        "messages": [{"role": "user", "content": "2 inch PVC pipe ka price kya hai?"}],
        "temperature": 0.0,
        "max_tokens": 80,
    }

    def do_request():
        req = urllib.request.Request(
            f"{serve['url']}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {serve['api_key']}",
                     "Content-Type": "application/json"},
            method="POST",
        )
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return time.time() - started, data, None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            return time.time() - started, None, f"HTTP {e.code}: {body}"
        except Exception as e:
            return time.time() - started, None, f"{type(e).__name__}: {e}"

    elapsed, data, err = await asyncio.to_thread(do_request)
    if err or not data:
        _bad(err or "API server returned no data")
    try:
        reply = data["choices"][0]["message"]["content"]
    except Exception:
        raise HTTPException(502, f"Unexpected API response shape: {str(data)[:200]}")
    return {"ok": True, "reply": reply, "model": serve.get("label") or data.get("model"),
            "ms": int(round(elapsed * 1000))}


# ---------- static ----------

if config.STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(config.STATIC)), name="static")


@app.get("/favicon.ico")
def favicon():
    p = config.STATIC / "favicon.svg"
    if p.exists():
        return FileResponse(p, media_type="image/svg+xml")
    raise HTTPException(404, "no favicon")


@app.get("/")
def index():
    p = config.STATIC / "index.html"
    if not p.exists():
        return JSONResponse({"error": "UI not built yet"}, status_code=500)
    return FileResponse(p, media_type="text/html")


@app.on_event("startup")
def startup():
    config.ensure_dirs()
    store.seed_sample_dataset()
