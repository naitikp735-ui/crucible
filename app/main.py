"""Crucible backend: FastAPI app for models, datasets, runs, training, brain, evaluate, test, serve, chat."""
import asyncio
import hashlib
import json
import math
import re
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import brain, bundle, config, data_prep, jobs, methods
from .db import Store, mask_api_key
from .jobs import JobConflict, JobManager, read_json, strip_ansi

# One-time safe move of repo-local data/ into ~/.crucible before the store opens it.
config.migrate_legacy_data()
store = Store()
manager = JobManager(store)
app = FastAPI(title="Crucible", docs_url=None, redoc_url=None, openapi_url=None)

EVENT_PREFIX = "@@C@@ "


# ---------- helpers ----------

def _effective_verdict(run, metrics):
    """Recompute a finished run's verdict from its recorded curves so fixes apply to old runs too."""
    if run.get("status") != "done":
        return run.get("verdict")
    train = (metrics or {}).get("train") or []
    valid = (metrics or {}).get("valid") or []
    if not train:
        return run.get("verdict")
    return brain.train_verdict(train, valid)


def _bad(msg: str):
    raise HTTPException(status_code=400, detail=msg)


def _conflict(msg: str):
    raise HTTPException(status_code=409, detail=msg)


def _load_tokenizer(model_path: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(model_path))


def _estimate_trainable(model_path: Path, num_layers: int, rank: int = 8):
    cfg = read_json(model_path / "config.json", {}) or {}
    h = int(cfg.get("hidden_size", 0))
    inter = int(cfg.get("intermediate_size", 0))
    nh = int(cfg.get("num_attention_heads", 0))
    nkv = int(cfg.get("num_key_value_heads", nh))
    layers = int(cfg.get("num_hidden_layers", 0))
    vocab = int(cfg.get("vocab_size", 0))
    head_dim = int(cfg.get("head_dim") or (h // nh if nh else 0))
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
            "rank": rank, "estimated": True,
            "adapter_mb": round(trained * per_layer_lora * 2 / 1e6, 2)}


def _save_every_for(iters: int) -> int:
    """Checkpoint cadence: more iterations -> wider spacing, keeping ~6-12 snapshots."""
    if iters <= 60:
        return 10
    if iters <= 240:
        return 20
    if iters <= 600:
        return 50
    if iters <= 1200:
        return 100
    return 200


def _estimate_seconds(model_slug: str, iters: int, batch: int, rank: int, grad_accum: int):
    """Rough wall-clock estimate; reuses real timings from earlier finished runs when available."""
    rates = []
    for r in store.list_runs():
        if r.get("status") == "done" and r.get("model_slug") == model_slug and r.get("duration_s") and r.get("iters"):
            rates.append(float(r["duration_s"]) / max(1, int(r["iters"])))
    if rates:
        rates.sort()
        sec_per_iter = rates[len(rates) // 2]
    else:
        cfg = read_json(jobs.model_path_for_slug(model_slug) / "config.json", {}) or {}
        h = int(cfg.get("hidden_size", 4096))
        layers = int(cfg.get("num_hidden_layers", 24))
        size_factor = (h / 896.0) ** 2 * (layers / 24.0)
        sec_per_iter = 0.20 * max(0.35, size_factor)
    scale = (1.0 + 0.25 * max(0, batch - 1)) * (1.0 + 0.15 * max(0, grad_accum - 1)) * (1.0 + 0.02 * max(0, rank - 8))
    est = max(2.0, iters * sec_per_iter * scale + 2.5)
    return {"seconds_min": max(2, int(round(est * 0.75))), "seconds_max": max(4, int(round(est * 1.45))),
            "basis": "earlier runs on this model" if rates else "rough model-size estimate"}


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
    method_id = str(payload.get("method") or "sft").strip().lower()
    method = methods.get_method(method_id)
    if not method:
        _bad(f"Unknown training method '{method_id}'")
    if method.get("locked") or not method.get("available"):
        _bad(f"{method['label']} is locked: {method.get('locked_reason') or method.get('reason') or 'not available'}")

    epochs = payload.get("epochs")
    if epochs in ("", None):
        epochs = None
    else:
        try:
            epochs = float(epochs)
        except (TypeError, ValueError):
            _bad("epochs must be a number")
        if not (0.5 <= epochs <= 50):
            _bad("epochs must be between 0.5 and 50")
    try:
        raw_iters = int(payload.get("iters", 120)) if epochs is None else payload.get("iters", None)
        lr = float(payload.get("learning_rate", 1e-4))
        max_seq = int(payload.get("max_seq_length", 512))
        batch = int(payload.get("batch_size", 1))
        layers_total = jobs.model_layers(model_path) or 24
        num_layers = int(payload.get("num_layers", min(8, layers_total)))
        rank = int(payload.get("rank", 8))
        dropout = float(payload.get("dropout", 0.0) or 0.0)
        lr_schedule = str(payload.get("lr_schedule") or "constant").lower()
        warmup = int(payload.get("warmup", 0) or 0)
        beta = float(payload.get("beta", 0.1) or 0.1)
        grad_accum = int(payload.get("grad_accumulation_steps", 1))
        seed = int(payload.get("seed", 0))
        raw_save_every = payload.get("save_every")
        save_every_in = None if raw_save_every in (None, "", 0, "0") else int(raw_save_every)
    except (TypeError, ValueError):
        _bad("iters, learning_rate, num_layers, batch_size, max_seq_length, rank, dropout, warmup, beta and grad_accumulation_steps must be numbers")
    if not (1e-6 <= lr <= 1e-2):
        _bad("learning rate must be between 1e-6 and 1e-2")
    if not (1 <= num_layers <= layers_total):
        _bad(f"LoRA layers must be between 1 and {layers_total} for this model")
    if not (1 <= batch <= 8):
        _bad("batch size must be between 1 and 8")
    if not (128 <= max_seq <= 2048):
        _bad("max seq length must be between 128 and 2048")
    if not (4 <= rank <= 64):
        _bad("LoRA rank must be between 4 and 64")
    if not (0.0 <= dropout <= 0.5):
        _bad("LoRA dropout must be between 0 and 0.5")
    if lr_schedule not in ("constant", "cosine", "linear"):
        _bad("lr_schedule must be constant, cosine or linear")
    if not (0 <= warmup <= 500):
        _bad("warmup must be between 0 and 500")
    if not (0.01 <= beta <= 1.0):
        _bad("beta must be between 0.01 and 1.0")
    if not (1 <= grad_accum <= 8):
        _bad("gradient accumulation must be between 1 and 8")
    if not (0 <= seed <= 100000):
        _bad("seed must be between 0 and 100000")
    if save_every_in is not None and not (1 <= save_every_in <= 500):
        _bad("save steps must be between 1 and 500")

    examples = store.load_dataset_examples(dataset_id)
    try:
        tokenizer = _load_tokenizer(model_path)
    except Exception as e:
        _bad(f"Could not load tokenizer for {model_slug}: {e}")
    plan = data_prep.plan_dataset(examples, tokenizer, max_seq)
    stats = plan["stats"]
    train_rows = stats["train_rows"]
    warnings: List[str] = []
    steps_per_epoch = max(1, math.ceil(train_rows / max(1, batch))) if train_rows else 1
    suggested_min = max(5, steps_per_epoch)
    suggested_max = max(suggested_min, steps_per_epoch * 2)
    if epochs is not None:
        iters = int(round(epochs * steps_per_epoch))
        if iters > 2000:
            warnings.append(f"{epochs:g} epochs would need {iters} iterations (max 2000); capped at 2000.")
            iters = 2000
        iters = max(5, iters)
        actual_epochs = iters / steps_per_epoch if train_rows else 0.0
    else:
        try:
            iters = int(raw_iters)
        except (TypeError, ValueError):
            _bad("iters must be a number")
        actual_epochs = iters / max(train_rows / batch, 1e-9) if train_rows else 0.0
    if not (5 <= iters <= 2000):
        _bad("iters must be between 5 and 2000")

    if stats["used"] < 10:
        warnings.append(f"Very small dataset: only {stats['used']} usable rows — expect weak, narrow results.")
    elif stats["used"] < 100:
        warnings.append(f"Small dataset ({stats['used']} usable rows): answers will stay narrow. 100+ varied rows usually help quality more than extra iterations.")
    if stats["oversized"] > 0:
        warnings.append(f"{stats['oversized']} row(s) exceed {max_seq} tokens and will be dropped.")
    if train_rows and actual_epochs < 1:
        warnings.append(f"Less than one epoch ({actual_epochs:.2f}): each training row is seen less than once.")
    if train_rows and actual_epochs >= 3 and stats["used"] < 100:
        warnings.append(
            f"{actual_epochs:.1f} epochs on {stats['used']} rows: small datasets memorize quickly. "
            f"Try 1–2 epochs (~{suggested_min}–{suggested_max} iterations) and keep the best validation checkpoint."
        )
    if train_rows and actual_epochs > 12:
        warnings.append(f"High repetition (~{actual_epochs:.0f} epochs): watch validation loss for overfitting. You can refine from the best checkpoint.")
    if iters > 600:
        warnings.append("Long run: this can take several minutes on this Mac; checkpoints are spaced out and brain snapshots are sampled.")
    if rank > 32:
        warnings.append("Very high LoRA rank: larger adapter and slower steps; 8–32 is usually enough for small datasets.")
    if stats["multi_turn"] > 0:
        warnings.append("Multi-turn rows: the installed mlx-lm trainer masks all turns except the final assistant reply. Earlier turns give context but are not trained.")
    if method.get("needs_preference"):
        train_pref = len(data_prep.preference_rows(plan["train"]))
        valid_pref = len(data_prep.preference_rows(plan["valid"]))
        if stats["preference_rows"] < 2 or train_pref < 1 or valid_pref < 1:
            warnings.append("ORPO/DPO need at least 2 usable rows with prompt, chosen and rejected answers (a valid split with both train and validation preference rows).")
    elif stats["preference_rows"]:
        warnings.append(f"{stats['preference_rows']} row(s) include a rejected answer; {method['label']} trains on the chosen answer only. Pick ORPO or DPO to use rejected answers.")
    if lr_schedule == "constant" and warmup > 0:
        warnings.append("Warmup only applies with the cosine or linear learning-rate schedule; ignored for constant.")

    trainable = _estimate_trainable(model_path, num_layers, rank)
    ram = _estimate_ram(model_path, trainable["layers"], batch, max_seq)
    if method.get("memory_factor", 1.0) != 1.0:
        ram["estimated_gb"] = round(ram["estimated_gb"] * method["memory_factor"], 2)
        ram["method_factor"] = method["memory_factor"]
    blocker = None
    if stats["used"] < 2 or stats["valid_rows"] < 1:
        blocker = "Dataset needs at least 2 usable rows (after filtering) to train and validate."
    elif method.get("needs_preference"):
        train_pref = len(data_prep.preference_rows(plan["train"]))
        valid_pref = len(data_prep.preference_rows(plan["valid"]))
        if stats["preference_rows"] < 2 or train_pref < 1 or valid_pref < 1:
            blocker = ("ORPO/DPO need prompt, chosen and rejected answer rows (at least 2 usable rows, with a valid split). "
                       "Upload a preference JSONL/CSV or export edited feedback as a preference file first.")
    if blocker is None and ram["estimated_gb"] > ram["available_gb"] * 0.85:
        blocker = (f"Estimated RAM {ram['estimated_gb']} GB is too close to available "
                   f"{ram['available_gb']} GB. Lower batch size or seq length, or free memory.")
    if blocker is None and manager.is_busy():
        blocker = manager.busy_reason()

    save_every = save_every_in if save_every_in is not None else _save_every_for(iters)
    steps_per_report = max(1, min(5, iters // 10 or 1))
    steps_per_eval = save_every
    cfg = {
        "method": method_id,
        "iters": iters, "learning_rate": lr, "num_layers": num_layers,
        "batch_size": batch, "max_seq_length": max_seq,
        "rank": rank, "dropout": dropout, "lr_schedule": lr_schedule, "warmup": warmup,
        "beta": beta, "grad_accumulation_steps": grad_accum, "seed": seed,
        "save_every": save_every, "steps_per_report": steps_per_report,
        "steps_per_eval": steps_per_eval, "epochs": round(actual_epochs, 2),
    }
    time_est = _estimate_seconds(model_slug, iters, batch * grad_accum, rank, grad_accum)
    if method.get("memory_factor", 1.0) != 1.0:
        time_est["seconds_min"] = int(round(time_est["seconds_min"] * method["memory_factor"]))
        time_est["seconds_max"] = int(round(time_est["seconds_max"] * method["memory_factor"]))
    seq, preview_run_id = store.next_run_id()
    preview_run = {
        "id": preview_run_id, "model_path": str(model_path),
        "run_dir": str(config.RUNS / preview_run_id),
        "adapter_path": str(config.ADAPTERS / preview_run_id),
        "iters": iters, "config": cfg,
    }
    command_preview = shlex.join(jobs.build_train_cmd(preview_run))
    return {
        "can_start": blocker is None, "blocker": blocker,
        "stats": stats, "samples": plan["samples"],
        "epochs": round(actual_epochs, 2), "epochs_requested": epochs,
        "iterations": iters,
        "suggested_iters": {"min": suggested_min, "max": suggested_max} if train_rows else None,
        "trainable": trainable, "ram": ram,
        "warnings": warnings, "config": cfg, "method": method,
        "command_preview": command_preview,
        "time_est": time_est,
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


def _public_api_key(row):
    return {
        "id": row["id"],
        "key_masked": mask_api_key(row["key"]),
        "label": row.get("label") or "",
        "system_prompt": row.get("system_prompt") or "",
        "daily_limit": int(row.get("daily_limit") or 0),
        "usage_today": store.usage_today(row["id"]),
        "created_at": row.get("created_at"),
    }


_DISK_CACHE = {"ts": 0.0, "data": None}


def _cached_disk():
    now = time.time()
    if not _DISK_CACHE["data"] or now - _DISK_CACHE["ts"] > 20:
        _DISK_CACHE["data"] = config.disk_usage()
        _DISK_CACHE["ts"] = now
    return _DISK_CACHE["data"]


def _test_item_key(prompt, system):
    raw = f"{system}\x00{prompt}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _test_scores(run_id, test_set_id, total_items, marks=None):
    marks = marks if marks is not None else store.list_test_marks(run_id, test_set_id)
    out = {}
    for col in ("base", "prompted", "trained"):
        passed = sum(1 for m in marks if m["column_name"] == col and m["passed"])
        marked = sum(1 for m in marks if m["column_name"] == col)
        out[col] = {
            "passed": passed, "marked": marked, "total": total_items,
            "pct": round(passed * 100.0 / total_items, 1) if total_items else 0.0,
        }
    return out, {f"{m['item_key']}:{m['column_name']}": bool(m["passed"]) for m in marks}


def _catalog_public():
    total_ram = psutil.virtual_memory().total / 1e9
    return [{**c, **jobs.model_fit(c.get("size_gb"), total_ram)} for c in config.CATALOG]


async def _json_object(request: Request):
    try:
        body = await request.json()
    except Exception:
        _bad("Request body must be JSON")
    if not isinstance(body, dict):
        _bad("Request body must be a JSON object")
    return body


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
        train_preview = (m.get("train") or [])[-240:]
        cfg = r.get("config") or {}
        best = m.get("best_checkpoint") or None
        active = jobs.active_checkpoint(r)
        fused_exists = bool(r.get("fused_path") and Path(r["fused_path"]).exists())
        fused_stale = bool(fused_exists and cfg.get("fused_checkpoint") is not None
                           and str(cfg.get("fused_checkpoint")) != str(active))
        runs.append({
            "metrics": {"train": train_preview},
            "id": r["id"], "seq": r["seq"], "model_slug": r["model_slug"],
            "dataset_id": r["dataset_id"], "dataset_name": r["dataset_name"],
            "iters": r["iters"], "status": r["status"], "error": r["error"],
            "created_at": r["created_at"], "started_at": r["started_at"],
            "finished_at": r["finished_at"], "duration_s": r["duration_s"],
            "initial_train_loss": r["initial_train_loss"], "final_train_loss": r["final_train_loss"],
            "initial_val_loss": r["initial_val_loss"], "final_val_loss": r["final_val_loss"],
            "verdict": _effective_verdict(r, m), "fused_path": r["fused_path"],
            "adapter_path": r["adapter_path"], "run_dir": r["run_dir"],
            "rank": cfg.get("rank", 8), "num_layers": cfg.get("num_layers"),
            "active_checkpoint": active, "best_step": best.get("step") if best else None,
            "fused_exists": fused_exists, "fused_stale": fused_stale,
            "fused_checkpoint": cfg.get("fused_checkpoint"),
            "resumed_from": cfg.get("resumed_from"),
            "has_adapter": (Path(r["adapter_path"]) / "adapters.safetensors").exists(),
        })
    downloaded = [m for m in models if m["downloaded"]]
    active_saved = store.get_meta("active_model")
    active_model = next((m["slug"] for m in downloaded if m["slug"] == active_saved), None)
    if not active_model:
        active_model = next((m["slug"] for m in downloaded if m.get("default")), None) or (
            downloaded[0]["slug"] if downloaded else None)
    return {
        "system": {**jobs.system_info(), "data_dir": str(config.DATA)},
        "disk": _cached_disk(),
        "job": manager.snapshot(),
        "serve": manager.serve_public(),
        "models": models,
        "fused": fused,
        "datasets": store.list_datasets(),
        "api_keys": [_public_api_key(k) for k in store.list_api_keys()],
        "runs": runs,
        "default_model": active_model,
        "active_model": active_model,
        "catalog": _catalog_public(),
        "methods": methods.available_methods(),
        "help": config.SETTING_HELP,
        "test_sets": [{"id": t["id"], "name": t["name"], "count": len(t["items"]),
                       "created_at": t["created_at"]} for t in store.list_test_sets()],
        "feedback_count": len(store.list_feedback(limit=1000)),
        "limits": data_prep.summarize_training_limits(),
    }


# ---------- models ----------

@app.post("/api/models/active")
async def models_active(request: Request):
    """Explicitly select which downloaded model Train / Playground / Home / Export use."""
    body = await request.json()
    slug = str(body.get("slug") or "").strip()
    if not slug or not jobs.is_model_downloaded(slug):
        _bad(f"Model '{slug}' is not downloaded on this Mac")
    store.set_meta("active_model", slug)
    return {"ok": True, "active_model": slug, "label": _model_label(slug)}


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


@app.delete("/api/models/{slug}")
def model_delete(slug: str):
    """Delete a downloaded base model from disk (frees real disk space)."""
    if not jobs.is_model_downloaded(slug):
        raise HTTPException(404, f"Model '{slug}' is not downloaded")
    job = manager.snapshot() or {}
    jmeta = job.get("meta") or {}
    if job.get("status") == "running":
        if job.get("kind") == "download" and jmeta.get("slug") == slug:
            _conflict("Wait for this model download to finish before deleting it.")
        if job.get("kind") in ("train", "fuse"):
            run = store.get_run(jmeta.get("run_id") or str(job.get("ref") or ""))
            if run and run.get("model_slug") == slug:
                _conflict("A run using this model is busy. Stop it first.")
    serve = manager.serve_public()
    if serve and serve.get("source_kind") == "model" and serve.get("ref") == slug:
        _conflict("The API server is serving this model. Stop the API server first.")
    path = jobs.model_path_for_slug(slug)
    freed = jobs.dir_size_bytes(path) if path.exists() else 0
    if path.exists():
        shutil.rmtree(path)
    reg = jobs.load_registry()
    if slug in reg:
        reg.pop(slug, None)
        jobs.save_registry(reg)
    if store.get_meta("active_model") == slug:
        store.set_meta("active_model", None)
    _DISK_CACHE["ts"] = 0.0
    return {"ok": True, "freed_bytes": freed}


@app.get("/api/disk")
def disk():
    data = config.disk_usage()
    _DISK_CACHE["data"] = data
    _DISK_CACHE["ts"] = time.time()
    return data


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
        system = next((m["content"] for m in e["messages"] if m["role"] == "system"), "")
        first_user = next((m["content"] for m in e["messages"] if m["role"] == "user"), "")
        first_asst = next((m["content"] for m in e["messages"] if m["role"] == "assistant"), "")
        preview.append({"system": system, "prompt": first_user, "completion": first_asst})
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
                               prompt_col=body.get("prompt_col"), completion_col=body.get("completion_col"),
                               system_col=body.get("system_col"))
    except ValueError as e:
        _bad(str(e))
    return ds


@app.get("/api/datasets/{dataset_id}/examples")
def dataset_examples(dataset_id: str, limit: int = 10):
    """Raw JSONL of the first N conversations (used to prefill Data Maker examples)."""
    ds = store.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(404, "dataset not found")
    try:
        examples = store.load_dataset_examples(dataset_id)
    except Exception:
        examples = []
    rows = examples[:max(1, min(int(limit or 10), 50))]
    content = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows)
    return {"id": dataset_id, "name": ds["name"], "count": len(rows), "content": content}


@app.delete("/api/datasets/{dataset_id}")
def dataset_delete(dataset_id: str):
    try:
        ok = store.delete_dataset(dataset_id)
    except ValueError as e:
        _bad(str(e))
    if not ok:
        raise HTTPException(404, "dataset not found")
    return {"ok": True}


# ---------- API keys ----------

@app.get("/api/keys")
def keys_list():
    return {"keys": [_public_api_key(k) for k in store.list_api_keys()]}


@app.post("/api/keys")
async def key_create(request: Request):
    body = await _json_object(request)
    label = body.get("label", "")
    prompt = body.get("system_prompt", "")
    if not isinstance(label, str) or not isinstance(prompt, str):
        _bad("label and system_prompt must be strings")
    daily_limit = body.get("daily_limit", 0)
    try:
        row = store.create_api_key(label=label, system_prompt=prompt, daily_limit=daily_limit)
    except ValueError as e:
        _bad(str(e))
    return {**_public_api_key(row), "key": row["key"]}


@app.patch("/api/keys/{key_id}")
async def key_update(key_id: int, request: Request):
    body = await _json_object(request)
    label = body.get("label") if "label" in body else None
    prompt = body.get("system_prompt") if "system_prompt" in body else None
    daily_limit = body.get("daily_limit") if "daily_limit" in body else None
    if (label is not None and not isinstance(label, str)) or (
            prompt is not None and not isinstance(prompt, str)):
        _bad("label and system_prompt must be strings")
    if not store.get_api_key_by_id(key_id):
        raise HTTPException(404, "API key not found")
    try:
        row = store.update_api_key(key_id, label=label, system_prompt=prompt, daily_limit=daily_limit)
    except ValueError as e:
        _bad(str(e))
    return _public_api_key(row)


@app.delete("/api/keys/{key_id}")
def key_delete(key_id: int):
    row = store.get_api_key_by_id(key_id)
    if not row:
        raise HTTPException(404, "API key not found")
    serve = manager.serve_public()
    if serve and serve.get("api_key_id") == key_id:
        _conflict("Stop the API server before deleting the key it is using.")
    store.delete_api_key(key_id)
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
    probe_messages = p["valid"][0]["messages"]
    probe = next((m["content"] for m in probe_messages if m["role"] == "user"), "")
    probe_system = next((m["content"] for m in probe_messages if m["role"] == "system"), "")
    if cfg.get("method") in ("orpo", "dpo"):
        train_rows = data_prep.preference_rows(p["train"])
        valid_rows = data_prep.preference_rows(p["valid"])
    else:
        train_rows, valid_rows = p["train"], p["valid"]
    data_prep.write_jsonl(run_dir / "train.jsonl", train_rows)
    data_prep.write_jsonl(run_dir / "valid.jsonl", valid_rows)
    ds_file = store.dataset_path(dataset_id)
    ds_hash = hashlib.sha256(ds_file.read_bytes()).hexdigest()[:16] if ds_file.exists() else ""
    full_cfg = {**cfg, "dataset_hash": ds_hash,
                "train_rows": len(train_rows), "valid_rows": len(valid_rows),
                "oversized_dropped": plan["stats"]["oversized"],
                "probe_system": probe_system}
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
    cfg = run.get("config") or {}
    active = jobs.active_checkpoint(run)
    best = metrics.get("best_checkpoint") or None
    fused_exists = bool(run.get("fused_path") and Path(run["fused_path"]).exists())
    fused_stale = bool(fused_exists and cfg.get("fused_checkpoint") is not None
                       and str(cfg.get("fused_checkpoint")) != str(active))
    # Older runs stored checkpoints without their validation loss; fill it from
    # the recorded validation curve without rewriting the run's metrics file.
    saved_ckpts = []
    for c in metrics.get("checkpoints") or []:
        item = dict(c)
        if item.get("val_loss") is None:
            vl = jobs.checkpoint_val_loss(item.get("step"), metrics.get("valid") or [])
            if vl is not None:
                item["val_loss"] = vl
        saved_ckpts.append(item)
    return {
        **run,
        "verdict": _effective_verdict(run, metrics),
        "metrics": metrics,
        "active_checkpoint": active,
        "best_checkpoint": best,
        "checkpoints_saved": saved_ckpts,
        "fused_stale": fused_stale,
        "resumed_from": cfg.get("resumed_from"),
        "resumed_from_step": cfg.get("resumed_from_step"),
        "method": cfg.get("method", "sft"),
        "brain_meta": {
            "probe_prompt": brain_data.get("probe_prompt"),
            "probe_system": brain_data.get("probe_system") or cfg.get("probe_system") or "",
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
    out = []
    for r in store.list_runs():
        run = store.get_run(r["id"])
        m = read_json(Path(run["run_dir"]) / "metrics.json", {}) or {}
        run["verdict"] = _effective_verdict(run, m)
        out.append(run)
    return {"runs": out}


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


def _valid_items(run, limit=None):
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
            messages = e.get("messages", [])
            prompt = next((m["content"] for m in messages if m["role"] == "user"), "")
            ref = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
            system = next((m["content"] for m in messages if m["role"] == "system"), "")
            if prompt:
                rows.append({"prompt": prompt, "reference": ref, "system": system})
            if limit and len(rows) >= limit:
                break
    return rows


@app.get("/api/runs/{run_id}/valid")
def run_valid(run_id: str, limit: int = 5):
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return {"valid": _valid_items(run, max(1, min(limit, 20)))}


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
    for suffix in (".zip", ".json"):
        try:
            (config.EXPORTS / f"crucible-{run_id}-bundle{suffix}").unlink(missing_ok=True)
        except OSError:
            pass
    return {"ok": True}


@app.post("/api/runs/{run_id}/fuse")
def run_fuse(run_id: str):
    try:
        return manager.start_fuse(run_id)
    except JobConflict as e:
        _conflict(str(e))
    except ValueError as e:
        _bad(str(e))


@app.get("/api/runs/{run_id}/proof")
def run_proof(run_id: str):
    """Live proof manifest: exact command, real files with fresh SHA-256, logs and checks."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return bundle.build_proof(run, store)


@app.post("/api/runs/{run_id}/export")
def run_export_bundle(run_id: str):
    """Package fused model, adapter, data, logs and Mac/GPU scripts into a zip under data/exports/."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    job = manager.snapshot() or {}
    if job.get("status") == "running" and job.get("kind") == "train" and job.get("ref") == run_id:
        _conflict("Wait for training to finish before exporting this run")
    try:
        return bundle.export_bundle(run, store)
    except Exception as e:
        _bad(f"Could not build bundle: {type(e).__name__}: {e}")


@app.get("/api/runs/{run_id}/export/download")
def run_export_download(run_id: str):
    p = config.EXPORTS / f"crucible-{run_id}-bundle.zip"
    if not p.exists():
        raise HTTPException(404, "No bundle exported for this run yet. Click 'Download portable bundle' first.")
    return FileResponse(p, media_type="application/zip", filename=p.name)


@app.delete("/api/runs/{run_id}/fused")
def run_fused_delete(run_id: str):
    """Remove only the local fused copy (~276 MB); keeps run, adapter, checkpoints and bundles."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    job = manager.snapshot() or {}
    if job.get("status") == "running" and job.get("kind") == "fuse" and job.get("ref") == run_id:
        _conflict("Fuse is still running for this run")
    serve = manager.serve_public()
    if serve and serve.get("source_kind") == "fused" and serve.get("ref") == run_id:
        _conflict("The API server is serving this fused model. Stop the API server first.")
    fused_path = run.get("fused_path")
    freed = 0
    if fused_path:
        fp = Path(fused_path)
        if fp.exists():
            freed = jobs.dir_size_bytes(fp)
            shutil.rmtree(fp, ignore_errors=True)
    cfg = dict(run.get("config") or {})
    cfg.pop("fused_checkpoint", None)
    store.update_run(run_id, fused_path=None, config=cfg)
    return {"ok": True, "freed_bytes": freed, "fused_path": None}


@app.post("/api/runs/{run_id}/checkpoint")
async def run_checkpoint(run_id: str, request: Request):
    """Switch the active adapter to a saved checkpoint (e.g. best validation loss)."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    body = await request.json()
    want = body.get("step")
    adapter_dir = Path(run["adapter_path"])
    dst = adapter_dir / "adapters.safetensors"
    ckpt_dir = Path(run["run_dir"]) / "checkpoints"
    final_backup = ckpt_dir / "final.safetensors"
    cfg = dict(run.get("config") or {})
    if want in (None, "final"):
        # The final adapter may have been overwritten by an earlier checkpoint switch,
        # so keep a copy of it the first time we switch away and restore from there.
        src = final_backup if final_backup.exists() else dst
        if not src.exists():
            _bad("No final adapter exists for this run")
        new_active = "final"
    else:
        try:
            step = int(want)
        except (TypeError, ValueError):
            _bad("step must be a checkpoint number or 'final'")
        src = ckpt_dir / f"step_{step:04d}.safetensors"
        if not src.exists():
            _bad(f"No saved checkpoint step {step} for {run_id}")
        new_active = step
    job = manager.snapshot() or {}
    if job.get("status") == "running" and job.get("kind") in ("train", "fuse") and job.get("ref") == run_id:
        _conflict("Wait for the current job on this run to finish")
    serve = manager.serve_public()
    if serve and serve.get("source_kind") == "run" and serve.get("ref") == run_id:
        _conflict("The API server is using this adapter. Stop the API server first, or serve the fused model.")
    try:
        if want not in (None, "final") and not final_backup.exists() and dst.exists():
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dst, final_backup)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
    except OSError as e:
        _bad(f"Could not switch checkpoint: {e}")
    cfg["active_checkpoint"] = new_active
    store.update_run(run_id, config=cfg)
    return _run_detail(store.get_run(run_id))


@app.post("/api/runs/{run_id}/resume")
async def run_resume(run_id: str, request: Request):
    """Refine / continue training from the latest saved weights into a new linked run."""
    run = store.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    body = {}
    try:
        raw = await request.body()
        if raw:
            body = json.loads(raw) or {}
    except Exception:
        body = {}
    if run.get("status") == "running":
        _conflict(f"{run_id} is still running")
    ckpts = []
    for p in (Path(run["run_dir"]) / "checkpoints").glob("step_*.safetensors"):
        m = re.match(r"step_(\d+)\.safetensors$", p.name)
        if m:
            ckpts.append((int(m.group(1)), p))
    resume_file = None
    step = None
    if ckpts:
        ckpts.sort()
        step, resume_file = ckpts[-1]
    else:
        adapter_file = Path(run["adapter_path"]) / "adapters.safetensors"
        if adapter_file.exists():
            step = int((run.get("config") or {}).get("iters") or run.get("iters") or 0)
            resume_file = adapter_file
    if not resume_file:
        _bad(f"{run_id} has no saved weights to refine from")
    cfg = run["config"]
    try:
        extra_iters = int(body.get("iters") or body.get("extra_iters") or 120)
    except (TypeError, ValueError):
        _bad("iters must be a number")
    if not (5 <= extra_iters <= 2000):
        _bad("Refine iterations must be between 5 and 2000")
    train_body = {
        "model": run["model_slug"], "dataset_id": run["dataset_id"],
        "method": cfg.get("method", "sft"),
        "iters": extra_iters,
        "learning_rate": float(body.get("learning_rate") or cfg.get("learning_rate", 1e-4)),
        "num_layers": int(cfg.get("num_layers", 8)),
        "batch_size": int(body.get("batch_size") or cfg.get("batch_size", 1)),
        "max_seq_length": int(cfg.get("max_seq_length", 512)),
        "rank": int(cfg.get("rank", 8)),
        "dropout": float(cfg.get("dropout", 0.0)),
        "lr_schedule": cfg.get("lr_schedule", "constant"),
        "warmup": int(cfg.get("warmup", 0)),
        "beta": float(cfg.get("beta", 0.1)),
        "grad_accumulation_steps": int(body.get("grad_accumulation_steps") or cfg.get("grad_accumulation_steps", 1)),
        "seed": int(cfg.get("seed", 0)),
    }
    plan = _preflight(train_body)
    if not plan["can_start"]:
        _bad(plan["blocker"] or "Cannot start training")
    new_run = _create_and_start_run(train_body, plan, extra_cfg={
        "resume_adapter_file": str(resume_file),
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
    raw_items = body.get("items") if body.get("items") is not None else body.get("prompts")
    if not isinstance(raw_items, list) or not raw_items:
        _bad("Provide at least one prompt")
    default_supplied = "system" in body
    default_system = str(body.get("system") or "").strip()
    valid_systems = {r["prompt"]: r["system"] for r in _valid_items(run) if r.get("system")}
    items = []
    for raw in raw_items[:10]:
        if isinstance(raw, dict):
            prompt = str(raw.get("prompt") or raw.get("question") or "").strip()
            item_system = str(raw.get("system") or "").strip() if "system" in raw else None
        else:
            prompt = str(raw or "").strip()
            item_system = None
        if not prompt:
            continue
        if item_system is not None:
            system = item_system
        elif default_supplied:
            system = default_system
        else:
            system = valid_systems.get(prompt, "")
        items.append({"prompt": prompt, "system": system})
    if not items:
        _bad("Provide at least one prompt")
    max_tokens = int(body.get("max_tokens") or 160)
    temperature = float(body.get("temperature") or 0.0)
    cmd = [config.PYTHON, "-m", "app.eval_worker", "--model", run["model_path"],
           "--adapter-path", str(adapter_dir), "--prompts", json.dumps(items),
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
        {"prompt": item["prompt"], "system": item["system"],
         "base": base[i] if i < len(base) else "",
         "adapter": adapter[i] if i < len(adapter) else ""} for i, item in enumerate(items)],
        "identical": [bool(i < len(base) and i < len(adapter) and base[i].strip() == adapter[i].strip())
                      for i in range(len(items))]}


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


# ---------- test sets & 3-way comparison ----------

def _parse_test_items(body):
    items = []

    def add_item(prompt, system="", expected=""):
        prompt = str(prompt or "").strip()
        if not prompt:
            return
        items.append({"prompt": prompt[:4000], "system": str(system or "").strip()[:2000],
                      "expected": str(expected or "").strip()[:4000]})

    raw_items = body.get("items")
    if isinstance(raw_items, list):
        for raw in raw_items:
            if isinstance(raw, dict):
                add_item(raw.get("prompt") or raw.get("question"), raw.get("system"),
                         raw.get("expected") or raw.get("answer"))
            else:
                add_item(raw)
    content = body.get("content")
    if isinstance(content, str) and content.strip():
        text = content.strip()
        parsed_json = False
        if text.startswith("["):
            try:
                arr = json.loads(text)
                if isinstance(arr, list):
                    parsed_json = True
                    for raw in arr:
                        if isinstance(raw, dict):
                            add_item(raw.get("prompt") or raw.get("question"), raw.get("system"),
                                     raw.get("expected") or raw.get("answer"))
                        else:
                            add_item(raw)
            except json.JSONDecodeError:
                pass
        if not parsed_json:
            lines = [ln for ln in text.splitlines() if ln.strip()]
            first = lines[0].strip() if lines else ""
            header_cols = [c.strip().lower() for c in first.split(",")] if "," in first else []
            if header_cols and any(c in ("question", "prompt") for c in header_cols):
                import csv
                import io
                reader = csv.DictReader(io.StringIO(text))
                for row in reader:
                    low = {str(k).strip().lower(): v for k, v in row.items() if k}
                    add_item(low.get("prompt") or low.get("question"), low.get("system"),
                             low.get("expected") or low.get("answer"))
            else:
                parsed_line = False
                for ln in lines:
                    s = ln.strip()
                    if s.startswith("{"):
                        try:
                            obj = json.loads(s)
                            if isinstance(obj, dict):
                                parsed_line = True
                                add_item(obj.get("prompt") or obj.get("question"), obj.get("system"),
                                         obj.get("expected") or obj.get("answer"))
                                continue
                        except json.JSONDecodeError:
                            pass
                    if not parsed_line or not s.startswith("{"):
                        if not s.startswith("#"):
                            add_item(s)
    seen, out = set(), []
    for it in items:
        key = (it["prompt"], it["system"])
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out[:200]


@app.get("/api/test-sets")
def test_sets_list():
    return {"test_sets": store.list_test_sets()}


@app.get("/api/test-sets/{ts_id}")
def test_set_get(ts_id: str):
    ts = store.get_test_set(ts_id)
    if not ts:
        raise HTTPException(404, "test set not found")
    return ts


@app.post("/api/test-sets/prompt")
async def test_set_prompt(request: Request):
    """Build a copy-paste prompt for new test questions from a saved dataset."""
    body = await _json_object(request)
    dataset_id = str(body.get("dataset_id") or "").strip()
    if not dataset_id:
        _bad("Pick a saved dataset first")
    ds = store.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(404, "dataset not found")
    try:
        examples = store.load_dataset_examples(dataset_id)
    except Exception:
        examples = []
    if not examples:
        _bad("This dataset has no conversations to build questions from")
    try:
        count = int(body.get("count") or 10)
    except (TypeError, ValueError):
        _bad("count must be a number")
    count = max(4, min(count, 20))
    name = ds.get("name") or dataset_id
    prompt = data_prep.test_question_prompt(name, examples, count)
    return {"prompt": prompt, "count": count, "dataset_id": dataset_id, "dataset_name": name}


@app.post("/api/test-sets")
async def test_set_create(request: Request):
    body = await _json_object(request)
    items = _parse_test_items(body)
    if not items:
        _bad("Add at least one test question (separate from your training data)")
    if len(items) > 200:
        _bad("Too many questions (max 200 per test set)")
    name = str(body.get("name") or "My test questions").strip()[:80] or "My test questions"
    try:
        return store.add_test_set(name, items)
    except ValueError as e:
        _bad(str(e))


@app.delete("/api/test-sets/{ts_id}")
def test_set_delete(ts_id: str):
    if not store.delete_test_set(ts_id):
        raise HTTPException(404, "test set not found")
    return {"ok": True}


@app.post("/api/test/run")
async def test_run(request: Request):
    body = await _json_object(request)
    ts_id = str(body.get("test_set_id") or "")
    ts = store.get_test_set(ts_id)
    if not ts:
        _bad("Pick a test set first")
    run_id = str(body.get("run_id") or "")
    run = store.get_run(run_id)
    if not run:
        _bad("Pick a trained run to compare")
    adapter_dir = Path(run["adapter_path"])
    if not (adapter_dir / "adapters.safetensors").exists():
        _bad(f"{run_id} has no trained adapter yet")
    cfg = run.get("config") or {}
    if body.get("system") is not None:
        default_system = str(body.get("system") or "").strip()
    else:
        default_system = str(cfg.get("probe_system") or "").strip()
    try:
        max_tokens = int(body.get("max_tokens") or 160)
        temperature = float(body.get("temperature") or 0.0)
    except (TypeError, ValueError):
        _bad("max_tokens and temperature must be numbers")
    all_items = ts["items"]
    selected = all_items[:20]
    eval_items = [{"prompt": it["prompt"], "system": it.get("system") or ""} for it in selected]
    cmd = [config.PYTHON, "-m", "app.eval_worker", "--model", run["model_path"],
           "--adapter-path", str(adapter_dir), "--prompts", json.dumps(eval_items),
           "--max-tokens", str(max(32, min(max_tokens, 400))), "--temperature", str(round(temperature, 3)),
           "--triple", "--system", default_system]
    try:
        proc = await asyncio.to_thread(
            subprocess.run, cmd, cwd=str(config.ROOT), capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        _bad("Comparison timed out — try fewer test questions")
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith(EVENT_PREFIX):
            try:
                ev = json.loads(line[len(EVENT_PREFIX):])
            except Exception:
                continue
            if ev.get("event") == "done":
                result = ev
            elif ev.get("event") == "error":
                _bad(ev.get("error") or "comparison failed")
    if not result:
        tail = strip_ansi((proc.stderr or "").strip().splitlines()[-1] if (proc.stderr or "").strip() else "")
        _bad("Comparison failed" + (f": {tail}" if tail else ""))
    base = result.get("base") or []
    prompted = result.get("prompted") or []
    trained = result.get("trained") or []
    results = []
    for i, item in enumerate(selected):
        results.append({
            "item_key": _test_item_key(item["prompt"], item.get("system") or ""),
            "prompt": item["prompt"], "system": item.get("system") or "",
            "expected": item.get("expected") or "",
            "base": base[i] if i < len(base) else "",
            "prompted": prompted[i] if i < len(prompted) else "",
            "trained": trained[i] if i < len(trained) else "",
        })
    marks = store.list_test_marks(run_id, ts_id)
    keys = {r["item_key"] for r in results}
    marks = [m for m in marks if m["item_key"] in keys]
    scores, mark_map = _test_scores(run_id, ts_id, len(results), marks)
    return {
        "run_id": run_id, "test_set_id": ts_id, "system": default_system,
        "results": results, "total_items": len(all_items),
        "truncated": len(all_items) > len(selected),
        "scores": scores, "marks": mark_map,
    }


@app.get("/api/test/marks")
def test_marks_get(run_id: str = "", test_set_id: str = ""):
    ts = store.get_test_set(test_set_id)
    if not ts:
        raise HTTPException(404, "test set not found")
    marks = store.list_test_marks(run_id, test_set_id)
    total = min(len(ts["items"]), 20)
    scores, mark_map = _test_scores(run_id, test_set_id, total, marks)
    return {"run_id": run_id, "test_set_id": test_set_id, "marks": mark_map, "scores": scores}


@app.post("/api/test/marks")
async def test_mark_set(request: Request):
    body = await _json_object(request)
    run_id = str(body.get("run_id") or "")
    ts_id = str(body.get("test_set_id") or "")
    item_key = str(body.get("item_key") or "")
    column = str(body.get("column") or "")
    ts = store.get_test_set(ts_id)
    if not ts:
        _bad("unknown test set")
    if not store.get_run(run_id):
        _bad("unknown run")
    if not item_key:
        _bad("item_key is required")
    valid_keys = {_test_item_key(it["prompt"], it.get("system") or "") for it in ts["items"]}
    if item_key not in valid_keys:
        _bad("item_key does not belong to this test set")
    if column not in ("base", "prompted", "trained"):
        _bad("column must be base, prompted or trained")
    try:
        store.set_test_mark(run_id, ts_id, item_key, column, bool(body.get("passed")))
    except ValueError as e:
        _bad(str(e))
    marks = store.list_test_marks(run_id, ts_id)
    scores, mark_map = _test_scores(run_id, ts_id, min(len(ts["items"]), 20), marks)
    return {"run_id": run_id, "test_set_id": ts_id, "marks": mark_map, "scores": scores}


# ---------- Data Maker ----------

@app.post("/api/datamaker/prompt")
async def datamaker_prompt(request: Request):
    body = await _json_object(request)
    documents = str(body.get("documents") or "").strip()
    if not documents:
        _bad("Paste your source documents first")
    if len(documents) > 200000:
        _bad("Documents are too long (max 200,000 characters). Split them into smaller batches.")
    examples = body.get("examples") or ""
    if isinstance(examples, list):
        examples = "\n".join(json.dumps(e, ensure_ascii=False) for e in examples)
    examples = str(examples or "").strip()
    try:
        count = data_prep.parse_conversation_count(body.get("count"))
    except ValueError as e:
        _bad(str(e))
    prompt = data_prep.data_maker_prompt(documents, examples or "(no example conversations provided)", count)
    return {"prompt": prompt, "count": count}


@app.post("/api/datamaker/parse")
async def datamaker_parse(request: Request):
    body = await _json_object(request)
    text = str(body.get("text") or "")
    if not text.strip():
        _bad("Paste the generated conversations first")
    examples, report = data_prep.parse_generated_conversations(text)
    return {"examples": examples, "report": report}


def _strip_code_fences(text: str) -> str:
    t = str(text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines)
    return t.strip()


def _cloud_generate(provider, api_key, model, prompt, base_url=None):
    """Call a user-chosen cloud chat API with the user's own key. Key is never stored or logged."""
    provider = (provider or "openai").lower()
    defaults = {"openai": ("https://api.openai.com/v1/chat/completions", "gpt-4o-mini"),
                "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openai/gpt-4o-mini"),
                "anthropic": ("https://api.anthropic.com/v1/messages", "claude-3-5-haiku-latest")}
    if provider not in defaults and provider != "custom":
        raise ValueError("provider must be openai, openrouter, anthropic or custom")
    model = str(model or "").strip() or defaults.get(provider, ("", ""))[1]
    if not model:
        raise ValueError("model is required")
    if provider == "custom":
        base = str(base_url or "").strip()
        if not base:
            raise ValueError("Base URL is required for a custom provider")
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Base URL must start with http:// or https://")
        if parsed.path.rstrip("/").endswith("/chat/completions"):
            url = base
        elif parsed.path.rstrip("/").endswith("/v1"):
            url = base.rstrip("/") + "/chat/completions"
        else:
            url = base.rstrip("/") + "/v1/chat/completions"
    else:
        url = defaults[provider][0]
    if provider == "anthropic":
        payload = {"model": model, "max_tokens": 4096,
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json", "accept": "application/json"}
    else:
        payload = {"model": model, "temperature": 0.7, "max_tokens": 4096,
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"Authorization": f"Bearer {api_key}", "content-type": "application/json",
                   "accept": "application/json"}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:400]
        except Exception:
            pass
        detail = detail.replace(api_key, "[redacted]") if api_key else detail
        raise RuntimeError(f"Cloud API returned HTTP {e.code}" + (f": {detail}" if detail else ""))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if api_key:
            msg = msg.replace(api_key, "[redacted]")
        raise RuntimeError(f"Cloud API request failed: {msg}")
    try:
        data = json.loads(raw)
    except Exception:
        raise RuntimeError("Cloud API returned a non-JSON response")
    try:
        if provider == "anthropic":
            blocks = data.get("content") or []
            text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict))
        else:
            msg = (data.get("choices") or [])[0].get("message") or {}
            text = msg.get("content") or ""
            if isinstance(text, list):
                text = "".join(str(c.get("text") or "") for c in text if isinstance(c, dict))
    except Exception:
        raise RuntimeError("Unexpected response shape from cloud API")
    return str(text or ""), model


@app.post("/api/datamaker/generate")
async def datamaker_generate(request: Request):
    """Optional: use the user's own cloud API key to write conversations. Key is never saved or logged."""
    body = await _json_object(request)
    documents = str(body.get("documents") or "").strip()
    if not documents:
        _bad("Paste your source documents first")
    if len(documents) > 200000:
        _bad("Documents are too long (max 200,000 characters). Split them into smaller batches.")
    api_key = str(body.get("api_key") or "").strip()
    if not api_key:
        _bad("Enter your own cloud API key, or copy the prompt and use it in a chat app yourself")
    provider = str(body.get("provider") or "openai").strip().lower()
    examples = body.get("examples") or ""
    if isinstance(examples, list):
        examples = "\n".join(json.dumps(e, ensure_ascii=False) for e in examples)
    examples = str(examples or "").strip()
    try:
        count = data_prep.parse_conversation_count(body.get("count"))
    except ValueError as e:
        _bad(str(e))
    prompt = data_prep.data_maker_prompt(documents, examples or "(no example conversations provided)", count)
    try:
        text, model = await asyncio.to_thread(
            _cloud_generate, provider, api_key, body.get("model"), prompt, body.get("base_url"))
    except ValueError as e:
        _bad(str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    cleaned = _strip_code_fences(text)
    examples_out, report = data_prep.parse_generated_conversations(cleaned)
    return {"examples": examples_out, "report": report, "raw": cleaned,
            "provider": provider, "model": model,
            "warning": None if examples_out else "Could not parse valid conversations from the reply. Review the raw text and edit it."}


# ---------- feedback -> new training file ----------

@app.get("/api/feedback")
def feedback_list(kind: Optional[str] = None):
    items = store.list_feedback(kind=kind, limit=500)
    return {"items": items, "count": len(items)}


@app.post("/api/feedback")
async def feedback_add(request: Request):
    body = await _json_object(request)
    kind = str(body.get("kind") or "up")
    try:
        row = store.add_feedback(
            run_id=str(body.get("run_id") or ""), model_ref=str(body.get("model_ref") or ""),
            prompt=str(body.get("prompt") or ""), response=str(body.get("response") or ""),
            kind=kind, edited=str(body.get("edited") or ""),
            system_prompt=str(body.get("system_prompt") or ""))
    except ValueError as e:
        _bad(str(e))
    return row


@app.delete("/api/feedback/{fb_id}")
def feedback_delete(fb_id: int):
    if not store.delete_feedback(fb_id):
        raise HTTPException(404, "feedback not found")
    return {"ok": True}


@app.post("/api/feedback/export")
async def feedback_export(request: Request):
    """Turn thumbs-up and edited answers into a brand-new dataset file."""
    body = await _json_object(request)
    as_preference = bool(body.get("as_preference"))
    ids = body.get("ids")
    if ids is not None:
        try:
            ids = {int(x) for x in ids}
        except (TypeError, ValueError):
            _bad("ids must be a list of numbers")
    kinds = ("edited",) if as_preference else ("up", "edited")
    examples = store.feedback_examples(kinds=kinds, ids=ids, include_preference=as_preference)
    if not examples:
        if as_preference:
            _bad("Need edited answers that differ from the model's original reply to build a preference file.")
        _bad("No feedback to export yet. Give a thumbs up or edit an answer first.")
    name = str(body.get("name") or ("Feedback preference pairs" if as_preference else "Feedback answers")).strip()[:80]
    name = name or "Feedback answers"
    content = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
    filename = "feedback-preferences.jsonl" if as_preference else "feedback.jsonl"
    try:
        ds = store.add_dataset(name, filename, content)
    except ValueError as e:
        _bad(str(e))
    return {"dataset": ds, "count": len(examples), "as_preference": as_preference}


# ---------- Hugging Face dataset search / import ----------

@app.get("/api/hf/datasets")
async def hf_datasets(q: str = "", limit: int = 8):
    try:
        items = await asyncio.to_thread(jobs.hf_search_datasets, q, limit)
    except Exception as e:
        raise HTTPException(502, f"Hugging Face search failed: {type(e).__name__}: {str(e)[:200]}")
    return {"items": items, "query": q}


@app.post("/api/hf/datasets/inspect")
async def hf_dataset_inspect(request: Request):
    body = await _json_object(request)
    ds_id = str(body.get("id") or "").strip()
    if not ds_id:
        _bad("Dataset id is required")
    split = str(body.get("split") or "train").strip() or "train"
    try:
        preview = await asyncio.to_thread(jobs.hf_inspect_dataset, ds_id, split, 5)
    except Exception as e:
        _bad(f"Could not preview rows: {type(e).__name__}: {str(e)[:300]}")
    return preview


@app.post("/api/hf/datasets/import")
async def hf_dataset_import(request: Request):
    body = await _json_object(request)
    ds_id = str(body.get("id") or "").strip()
    if not ds_id:
        _bad("Dataset id is required")
    split = str(body.get("split") or "train").strip() or "train"
    try:
        max_rows = int(body.get("max_rows") or 500)
    except (TypeError, ValueError):
        _bad("max_rows must be a number")
    max_rows = max(1, min(max_rows, 2000))
    pcol = str(body.get("prompt_col") or "").strip() or None
    ccol = str(body.get("completion_col") or "").strip() or None
    scol = str(body.get("system_col") or "").strip() or None
    if bool(pcol) != bool(ccol):
        _bad("Choose both a prompt column and a completion column, or leave both empty")
    try:
        rows = await asyncio.to_thread(jobs.hf_dataset_rows, ds_id, split, max_rows)
    except Exception as e:
        _bad(f"Could not download dataset rows: {type(e).__name__}: {str(e)[:300]}")
    if not rows:
        _bad("This split returned no rows")
    lines = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if pcol and ccol:
            if pcol not in row or ccol not in row:
                _bad(f"Column '{pcol if pcol not in row else ccol}' not found in this dataset")
            obj = {"prompt": row.get(pcol), "completion": row.get(ccol)}
            if scol:
                obj["system"] = row.get(scol)
        else:
            obj = row
        lines.append(json.dumps(obj, ensure_ascii=False, default=str))
    name = str(body.get("name") or ds_id.split("/")[-1]).strip()[:80] or "hf-dataset"
    try:
        ds = store.add_dataset(name, "hf-dataset.jsonl", "\n".join(lines))
    except ValueError as e:
        _bad("No usable rows found. Pick the prompt/completion columns that hold your question and answer. " + str(e))
    return {"dataset": ds, "fetched": len(rows)}


# ---------- API request logs / unanswered questions ----------

@app.get("/api/serve/logs")
def serve_logs(limit: int = 100, key_id: Optional[int] = None):
    return {"logs": store.list_api_logs(limit=limit, key_id=key_id)}


@app.get("/api/serve/unanswered")
def serve_unanswered(limit: int = 100):
    return {"items": store.list_unanswered(limit=limit)}


@app.post("/api/serve/logs/clear")
def serve_logs_clear():
    return {"cleared": store.clear_api_logs()}


@app.post("/api/serve/logs/{log_id}")
async def serve_log_update(log_id: int, request: Request):
    body = await _json_object(request)
    unanswered = body.get("unanswered")
    if not isinstance(unanswered, bool):
        _bad("unanswered must be true or false")
    row = store.mark_request(log_id, unanswered=unanswered, manual=True)
    if not row:
        raise HTTPException(404, "request log not found")
    return row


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


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _normalize_loopback_chat_url(raw: str) -> str:
    raw = str(raw or "").strip()
    if not raw:
        _bad("Endpoint URL is required")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        _bad("Endpoint URL must start with http:// or https://")
    if parsed.username or parsed.password:
        _bad("Endpoint URL must not contain credentials")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        _bad("API Tester only sends requests to this machine (127.0.0.1, localhost or ::1)")
    if parsed.fragment:
        _bad("Endpoint URL must not contain a fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        if path.endswith("/v1"):
            path = path + "/chat/completions"
        elif path in ("", "/"):
            path = "/v1/chat/completions"
        else:
            path = path + "/chat/completions"
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))


def _mask_key(key: str) -> str:
    if not key:
        return ""
    return f"{key[:4]}…{key[-4:]}" if len(key) > 10 else "••••"


@app.post("/api/serve/probe")
async def serve_probe(request: Request):
    """Send a real chat request (with the caller's key) to a loopback API and report the truth."""
    body = await request.json()
    url = _normalize_loopback_chat_url(body.get("url") or "http://127.0.0.1:8080/v1")
    key = str(body.get("api_key") or "").strip()
    model = str(body.get("model") or "crucible").strip() or "crucible"
    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        _bad("Enter a prompt to send")
    prompt = prompt[:8000]
    try:
        temperature = float(body.get("temperature", 0.0))
        max_tokens = int(body.get("max_tokens", 120))
    except (TypeError, ValueError):
        _bad("temperature and max_tokens must be numbers")
    temperature = max(0.0, min(2.0, temperature))
    max_tokens = max(16, min(1200, max_tokens))
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request_preview = {
        "method": "POST", "url": url,
        "headers": {"Content-Type": "application/json",
                    "Authorization": f"Bearer {_mask_key(key)}" if key else "(none)"},
        "body": payload, "key_present": bool(key),
    }

    def do_request():
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        started = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw = resp.read().decode("utf-8", "replace")
                status = resp.status
            return status, raw, None, time.time() - started
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")[:20000]
            return e.code, raw, None, time.time() - started
        except Exception as e:
            return None, "", f"{type(e).__name__}: {e}", time.time() - started

    status, raw, net_error, elapsed = await asyncio.to_thread(do_request)
    parsed = None
    try:
        parsed = json.loads(raw) if raw else None
    except Exception:
        parsed = None
    reply = None
    if isinstance(parsed, dict):
        try:
            reply = parsed["choices"][0]["message"]["content"]
        except Exception:
            reply = None
    error = net_error
    if error is None and status != 200:
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            detail = parsed["error"].get("message") or json.dumps(parsed["error"])
        else:
            detail = (raw or "").strip()[:300]
        error = f"HTTP {status}" + (f": {detail}" if detail else "")
    elif error is None and reply is None:
        error = "HTTP 200 but no choices[0].message.content in the response"
    ok = bool(status == 200 and error is None and reply is not None)
    return {
        "ok": ok,
        "http_status": status,
        "ms": int(round(elapsed * 1000)),
        "reply": reply,
        "json": parsed,
        "raw": raw[:20000],
        "error": error,
        "response_model": parsed.get("model") if isinstance(parsed, dict) else None,
        "request_preview": request_preview,
        "tested_at": time.time(),
    }


# ---------- guide ----------

@app.get("/guide")
def guide():
    pdf = config.ROOT / "docs" / "Crucible-User-Guide.pdf"
    if pdf.exists():
        return FileResponse(pdf, media_type="application/pdf", content_disposition_type="inline",
                            filename="Crucible-User-Guide.pdf")
    html = config.ROOT / "docs" / "guide.html"
    if html.exists():
        return FileResponse(html, media_type="text/html; charset=utf-8",
                            content_disposition_type="inline")
    raise HTTPException(404, "User guide is not available")


# ---------- static ----------

if config.STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(config.STATIC)), name="static")

if (config.ROOT / "screenshots").exists():
    app.mount("/screenshots", StaticFiles(directory=str(config.ROOT / "screenshots")), name="screenshots")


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
    store.remove_legacy_sample_dataset()
    store.ensure_default_api_key()
