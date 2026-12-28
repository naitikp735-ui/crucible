"""Single-active-job state machine + local job runners (download, train, fuse, serve)."""
import copy
import json
import math
import os
import platform
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

from . import brain, config

LOG_TAIL = 120
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\x1b[()][A-Z0-9]")
EVENT_PREFIX = "@@C@@ "

# ---------- state machine ----------


class JobConflict(Exception):
    pass


class JobTracker:
    def __init__(self, on_change=None):
        self._lock = threading.RLock()
        self.current = None
        self._on_change = on_change

    def _notify(self):
        if self._on_change:
            try:
                self._on_change(copy.deepcopy(self.current))
            except Exception:
                pass

    def is_running(self):
        with self._lock:
            return bool(self.current and self.current.get("status") == "running")

    def start(self, kind, ref, label, meta=None):
        with self._lock:
            if self.is_running():
                cur = self.current
                raise JobConflict(
                    f"{cur.get('label') or cur.get('kind')} is still running. Stop it before starting a new job.")
            self.current = {
                "kind": kind,
                "ref": ref,
                "label": label,
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "error": None,
                "progress": None,
                "log_tail": [],
                "meta": meta or {},
            }
            self._notify()
            return copy.deepcopy(self.current)

    def update(self, **fields):
        with self._lock:
            if not self.current:
                return
            self.current.update(fields)
            self._notify()

    def add_log(self, line):
        line = (line or "").rstrip()
        if not line:
            return
        with self._lock:
            if not self.current:
                return
            tail = self.current.setdefault("log_tail", [])
            tail.append(line)
            if len(tail) > LOG_TAIL:
                del tail[: len(tail) - LOG_TAIL]

    def finish(self, status="done", error=None):
        with self._lock:
            if not self.current:
                return
            if self.current.get("status") != "running":
                return
            self.current["status"] = status
            self.current["finished_at"] = time.time()
            if error is not None:
                self.current["error"] = str(error)
            self._notify()

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self.current)

    def restore(self, data):
        with self._lock:
            if not data:
                self.current = None
                return
            self.current = copy.deepcopy(data)
            if self.current.get("status") == "running":
                self.current["status"] = "failed"
                self.current["finished_at"] = time.time()
                self.current["error"] = "Interrupted by server restart"
                self._notify()


# ---------- helpers ----------


def strip_ansi(s):
    return ANSI_RE.sub("", s).replace("\r", "")


def free_port(start=None):
    if start is not None:
        for p in range(start, start + 60):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", p))
                    return p
                except OSError:
                    continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_tcp(port, timeout=10.0, proc=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            try:
                s.connect(("127.0.0.1", port))
                return True
            except OSError:
                time.sleep(0.1)
    return False


def http_get_status(url, headers=None, timeout=3):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def _registry_path():
    return config.MODELS / "registry.json"


def load_registry():
    data = read_json(_registry_path(), {})
    return data if isinstance(data, dict) else {}


def save_registry(reg):
    write_json_atomic(_registry_path(), reg)


def model_has_weights(path: Path):
    if not (path / "config.json").exists():
        return False
    if (path / "model.safetensors").exists() or (path / "model.safetensors.index.json").exists():
        return True
    return any(path.glob("*.safetensors"))


def model_path_for_slug(slug):
    return config.MODELS / slug


def is_model_downloaded(slug):
    return model_has_weights(model_path_for_slug(slug))


def dir_size_bytes(path: Path):
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def model_fit(size_gb, total_ram_gb=None):
    """Label whether a model fits this Mac's unified memory for LoRA training."""
    if total_ram_gb is None:
        total_ram_gb = psutil.virtual_memory().total / 1e9
    try:
        size = float(size_gb)
    except (TypeError, ValueError):
        return {"fit": "unknown", "fit_label": "Size unknown", "need_gb": None,
                "total_ram_gb": round(total_ram_gb, 1)}
    need = size * 2.0 + 2.5
    if need <= total_ram_gb * 0.5:
        fit, label = "easy", "Fits easily"
    elif need <= total_ram_gb * 0.85:
        fit, label = "tight", "Tight"
    else:
        fit, label = "too_big", "Too big"
    return {"fit": fit, "fit_label": label, "need_gb": round(need, 1),
            "total_ram_gb": round(total_ram_gb, 1)}


def models_payload(store):
    reg = load_registry()
    total_ram = psutil.virtual_memory().total / 1e9
    out = []
    seen = set()
    for c in config.CATALOG:
        slug = c["slug"]
        seen.add(slug)
        p = model_path_for_slug(slug)
        out.append({**c, "slug": slug, "kind": "catalog",
                    "license": c.get("license", "Apache 2.0"),
                    **model_fit(c.get("size_gb"), total_ram),
                    "downloaded": is_model_downloaded(slug),
                    "local_size_gb": round(dir_size_bytes(p) / 1e9, 2) if p.exists() else 0})
    for slug, meta in reg.items():
        if slug in seen:
            continue
        p = model_path_for_slug(slug)
        out.append({
            "slug": slug, "repo": meta.get("repo", slug), "label": meta.get("label", slug),
            "params": meta.get("params", "?"), "quant": meta.get("quant", "?"),
            "size_gb": meta.get("size_gb"), "layers": meta.get("layers"),
            "license": meta.get("license") or "Check Hugging Face repo",
            "default": False, "note": "Custom Hugging Face repo", "kind": "custom",
            **model_fit(meta.get("size_gb"), total_ram),
            "downloaded": is_model_downloaded(slug),
            "local_size_gb": round(dir_size_bytes(p) / 1e9, 2) if p.exists() else 0,
        })
    fused = []
    for r in store.list_runs():
        fp = r.get("fused_path")
        if fp and Path(fp).exists() and model_has_weights(Path(fp)):
            fused.append({"id": r["id"], "run_id": r["id"], "label": f"Fused {r['id']}",
                          "path": fp, "kind": "fused"})
    return out, fused


def build_train_cmd(run):
    """The exact trainer command for a run (used for launching and for Proof & artifacts)."""
    cfg = run.get("config") or {}
    iters = int(cfg.get("iters", run.get("iters") or 60))
    cmd = [
        config.PYTHON, "-m", "app.train_worker",
        "--model", str(run["model_path"]),
        "--data", str(run["run_dir"]),
        "--adapter-path", str(run["adapter_path"]),
        "--method", str(cfg.get("method", "sft")),
        "--iters", str(iters),
        "--learning-rate", str(cfg.get("learning_rate", run.get("lr", 1e-4))),
        "--num-layers", str(int(cfg.get("num_layers", run.get("num_layers", 8)))),
        "--batch-size", str(int(cfg.get("batch_size", run.get("batch_size", 1)))),
        "--max-seq-length", str(int(cfg.get("max_seq_length", run.get("max_seq_length", 512)))),
        "--save-every", str(int(cfg.get("save_every", 20))),
        "--steps-per-report", str(int(cfg.get("steps_per_report", 5))),
        "--steps-per-eval", str(int(cfg.get("steps_per_eval", cfg.get("save_every", 20)))),
        "--seed", str(int(cfg.get("seed", 0))),
        "--rank", str(int(cfg.get("rank", 8))),
        "--dropout", str(float(cfg.get("dropout", 0.0))),
        "--lr-schedule", str(cfg.get("lr_schedule", "constant")),
        "--warmup", str(int(cfg.get("warmup", 0))),
        "--beta", str(float(cfg.get("beta", 0.1))),
        "--grad-accumulation-steps", str(int(cfg.get("grad_accumulation_steps", 1))),
        "--mask-prompt",
    ]
    if cfg.get("resume_adapter_file"):
        cmd += ["--resume-adapter-file", str(cfg["resume_adapter_file"])]
    return cmd


# ---------- Hugging Face dataset search / inspect / import ----------

def _license_from_tags(tags, card_data=None):
    if isinstance(card_data, dict):
        lic = card_data.get("license")
        if isinstance(lic, list):
            lic = ", ".join(str(x) for x in lic)
        if lic:
            return str(lic)
    for t in tags or []:
        if isinstance(t, str) and t.startswith("license:"):
            return t.split(":", 1)[1]
    return "Unknown"


def hf_search_datasets(query, limit=8):
    """Search Hugging Face datasets live; returns size and licence metadata when available."""
    from huggingface_hub import HfApi
    api = HfApi()
    q = str(query or "").strip()
    found = api.list_datasets(search=q or None, limit=max(1, min(int(limit or 8), 20)),
                              sort="downloads")
    out = []
    for d in found:
        ds_id = getattr(d, "id", None) or str(d)
        tags = list(getattr(d, "tags", None) or [])
        lic = _license_from_tags(tags)
        size_bytes = None
        try:
            info = api.dataset_info(ds_id, files_metadata=True)
            siblings = getattr(info, "siblings", None) or []
            sizes = [getattr(s, "size", None) or 0 for s in siblings]
            if any(sizes):
                size_bytes = sum(sizes)
            card = getattr(info, "cardData", None)
            if isinstance(card, dict):
                lic = _license_from_tags(tags, card)
        except Exception:
            pass
        out.append({
            "id": ds_id,
            "downloads": int(getattr(d, "downloads", 0) or 0),
            "likes": int(getattr(d, "likes", 0) or 0),
            "license": lic,
            "size_bytes": size_bytes,
            "tags": [t for t in tags if not str(t).startswith("license:")][:8],
        })
    return out


def hf_inspect_dataset(dataset_id, split="train", preview_rows=5):
    from datasets import load_dataset
    ds = load_dataset(dataset_id, split=split or "train", streaming=True)
    rows, columns = [], []
    for row in ds:
        if not columns:
            columns = list(row.keys())
        clean = {}
        for k, v in row.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                clean[k] = v if not isinstance(v, str) else v[:500]
            else:
                clean[k] = json.dumps(v, ensure_ascii=False, default=str)[:500]
        rows.append(clean)
        if len(rows) >= preview_rows:
            break
    return {"id": dataset_id, "split": split or "train", "columns": columns, "rows": rows}


def hf_dataset_rows(dataset_id, split="train", max_rows=2000):
    from datasets import load_dataset
    ds = load_dataset(dataset_id, split=split or "train", streaming=True)
    rows = []
    for row in ds:
        rows.append(row)
        if len(rows) >= max_rows:
            break
    return rows


def build_fuse_cmd(run):
    return [config.PYTHON, "-m", "mlx_lm", "fuse",
            "--model", str(run["model_path"]),
            "--adapter-path", str(run["adapter_path"]),
            "--save-path", str(config.FUSED / run["id"])]


def active_checkpoint(run):
    cfg = run.get("config") or {}
    val = cfg.get("active_checkpoint", "final")
    return val if val != "final" else "final"


def checkpoint_val_loss(step, valid):
    """Pair a saved checkpoint step with the nearest real validation loss.

    MLX-LM reports the validation pass for step N at iteration N-1 (e.g. a
    checkpoint at step 300 is scored at iteration 299). Only accept a match
    within a few iterations so unrelated validation runs are never attached.
    """
    best = None
    try:
        step = int(step)
    except (TypeError, ValueError):
        return None
    for point in valid or []:
        try:
            it, vloss = int(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not math.isfinite(vloss):
            continue
        dist = min(abs(it - step), abs(it + 1 - step))
        if dist <= 3 and (best is None or dist < best[0]):
            best = (dist, round(vloss, 5))
    return best[1] if best else None


def system_info():
    try:
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        chip = platform.processor() or "Apple Silicon"
    vm = psutil.virtual_memory()
    return {
        "chip": chip,
        "total_mem_gb": round(vm.total / 1e9, 1),
        "available_mem_gb": round(vm.available / 1e9, 1),
        "used_mem_gb": round((vm.total - vm.available) / 1e9, 1),
        "platform": f"macOS {platform.mac_ver()[0]} · {platform.machine()}",
    }


def model_layers(model_path):
    cfg = read_json(Path(model_path) / "config.json", {}) or {}
    return int(cfg.get("num_hidden_layers") or 0)


# ---------- job manager ----------


class JobManager:
    def __init__(self, store):
        self.store = store
        self.tracker = JobTracker(on_change=self._persist)
        self._proc = None
        self._stop_flag = threading.Event()
        self.serve_info = None
        self._serve_procs = []
        self._serve_stopping = False
        self._restore()

    def _persist(self, job):
        try:
            self.store.set_meta("current_job", job)
        except Exception:
            pass

    def _restore(self):
        stale = self.store.get_meta("current_job")
        if stale and stale.get("kind") == "serve":
            # API server processes do not survive a Crucible restart, so a stored
            # serve job would otherwise show a phantom "running" API.
            self.store.set_meta("current_job", None)
            stale = None
        if stale:
            self.tracker.restore(stale)
            # A job that was still running when the app last exited cannot be
            # resumed automatically; mark it failed instead of showing a phantom
            # "running" job forever.
            if stale.get("status") in ("running", "stopping"):
                self.tracker.finish(
                    "failed",
                    "Interrupted when the Crucible server restarted. Any saved checkpoint was kept.",
                )

    # ----- public helpers -----
    def snapshot(self):
        return self.tracker.snapshot()

    def serve_public(self):
        return copy.deepcopy(self.serve_info) if self.serve_info else None

    def is_busy(self):
        return self.tracker.is_running()

    def busy_reason(self):
        cur = self.tracker.snapshot()
        if cur and cur.get("status") == "running":
            return f"{cur.get('label') or cur.get('kind')} is running. Stop it first."
        return None

    # ----- download -----
    def start_download(self, repo, meta=None):
        repo = (repo or "").strip()
        if not re.match(r"^[\w.-]+/[\w.-]+$", repo):
            raise ValueError("Model id must look like org/repo (e.g. mlx-community/Qwen2.5-0.5B-Instruct-4bit)")
        meta = meta or {}
        slug = meta.get("slug") or (config.catalog_entry(repo) or {}).get("slug") or config.slug_for_repo(repo)
        if is_model_downloaded(slug):
            raise ValueError(f"{slug} is already downloaded")
        label = meta.get("label") or (config.catalog_entry(repo) or {}).get("label") or repo
        self.tracker.start("download", ref=slug, label=f"Download {label}",
                           meta={"repo": repo, "slug": slug})
        self._stop_flag.clear()
        threading.Thread(target=self._run_download, args=(repo, slug, meta, label), daemon=True).start()
        return self.tracker.snapshot()

    def _run_download(self, repo, slug, meta, label):
        target = model_path_for_slug(slug)
        total = 0
        err = None
        try:
            from huggingface_hub import HfApi, snapshot_download
            try:
                info = HfApi().model_info(repo, files_metadata=True)
                total = sum((s.size or 0) for s in (info.siblings or []))
            except Exception:
                total = 0
            result = {}

            def worker():
                try:
                    result["path"] = snapshot_download(repo_id=repo, local_dir=str(target))
                except Exception as e:
                    result["error"] = f"{type(e).__name__}: {e}"

            t = threading.Thread(target=worker, daemon=True)
            t.start()
            while t.is_alive():
                size = dir_size_bytes(target)
                if self._stop_flag.is_set():
                    self.tracker.update(progress={"pct": 0, "detail": "cancelling download…"})
                    time.sleep(0.5)
                    self.tracker.finish("stopped", "Download cancelled (partial files kept)")
                    return
                pct = min(99.0, size * 100.0 / total) if total else None
                detail = (f"{size / 1e6:.0f} / {total / 1e6:.0f} MB" if total
                          else f"{size / 1e6:.0f} MB downloaded")
                self.tracker.update(progress={"pct": pct, "detail": detail})
                time.sleep(0.4)
            t.join()
            if "error" in result:
                err = result["error"]
            elif not model_has_weights(target):
                err = "download finished but no model weights were found"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        if err:
            self.tracker.add_log(err)
            self.tracker.finish("failed", err)
            return
        if not config.catalog_entry(repo):
            reg = load_registry()
            size_gb = meta.get("size_gb")
            if not size_gb:
                size_gb = round(dir_size_bytes(target) / 1e9, 2)
            reg[slug] = {"repo": repo, "label": meta.get("label") or label,
                         "params": meta.get("params", "custom"), "quant": meta.get("quant", "custom"),
                         "size_gb": size_gb,
                         "license": meta.get("license") or "Check Hugging Face repo",
                         "layers": model_layers(target)}
            save_registry(reg)
        self.tracker.update(progress={"pct": 100, "detail": "downloaded"})
        self.tracker.finish("done")

    # ----- train -----
    def start_train(self, run_id):
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"unknown run {run_id}")
        self.tracker.start("train", ref=run_id, label=f"Train {run_id}",
                           meta={"run_id": run_id, "model": run["model_slug"]})
        self._stop_flag.clear()
        threading.Thread(target=self._run_train, args=(run_id,), daemon=True).start()
        return self.tracker.snapshot()

    def _run_train(self, run_id):
        run = self.store.get_run(run_id)
        cfg = run["config"]
        iters = int(cfg["iters"])
        run_dir = Path(run["run_dir"])
        adapter_dir = Path(run["adapter_path"])
        run_dir.mkdir(parents=True, exist_ok=True)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        metrics = {"train": [], "valid": [], "logs": [], "started_at": time.time()}
        write_json_atomic(run_dir / "metrics.json", metrics)

        layers = model_layers(run["model_path"])
        num_layers = int(cfg["num_layers"])
        brain_data = {
            "probe_prompt": run.get("probe_prompt") or "",
            "probe_system": cfg.get("probe_system") or "",
            "layers": layers,
            "trained_layers": list(range(max(0, layers - num_layers), layers)),
            "modules": config.MODULES,
            "total_modules": layers * len(config.MODULES),
            "trained_modules": len(range(max(0, layers - num_layers), layers)) * len(config.MODULES),
            "base_probs": None,
            "snapshots": [],
            "created_at": time.time(),
        }
        write_json_atomic(run_dir / "brain.json", brain_data)

        now = time.time()
        self.store.update_run(run_id, status="running", started_at=now, finished_at=None,
                              duration_s=None, error=None)
        save_every = int(cfg.get("save_every", 20))
        steps_per_report = int(cfg.get("steps_per_report", 5))
        steps_per_eval = int(cfg.get("steps_per_eval", save_every))
        cmd = build_train_cmd(run)
        raw_log_path = run_dir / "trainer.log"
        raw_log_path.write_text("")
        started = time.time()
        error_text = None
        nan_flag = False
        trainable_seen = False
        seen_ckpts = set()
        last_good_ckpt = None
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        event_q = queue.Queue()

        def scan_checkpoints():
            nonlocal last_good_ckpt
            for p in sorted(adapter_dir.glob("*_adapters.safetensors")):
                m = re.match(r"(\d+)_adapters\.safetensors$", p.name)
                if not m:
                    continue
                step = int(m.group(1))
                if step in seen_ckpts:
                    continue
                seen_ckpts.add(step)
                dst = ckpt_dir / f"step_{step:04d}.safetensors"
                try:
                    shutil.copyfile(p, dst)
                except OSError:
                    continue
                last_good_ckpt = dst
                brain_q.put({"step": step, "adapter_file": str(dst), "ts": time.time()})

        probe_steps = {iters}
        steps_all = list(range(save_every, iters + 1, save_every))
        if steps_all:
            probe_steps.add(steps_all[-1])
            probe_steps.add(steps_all[0])
            stride = max(1, math.ceil(len(steps_all) / 6))
            probe_steps.update(steps_all[::stride])
        # Also force every snapshot probed on short runs (<= 6 checkpoints)
        if len(steps_all) <= 6:
            probe_steps.update(steps_all)

        brain_q = queue.Queue()
        brain_errors = []

        def brain_worker():
            while True:
                item = brain_q.get()
                if item is None:
                    break
                try:
                    self._make_brain_snapshot(run, brain_data_path, item,
                                              with_probs=item["step"] in probe_steps)
                    steps_done = len(read_json(brain_data_path, {}).get("snapshots", []))
                    cur = self.tracker.snapshot() or {}
                    job_meta = dict(cur.get("meta") or {})
                    job_meta["brain_steps"] = steps_done
                    self.tracker.update(meta=job_meta)
                except Exception as e:
                    brain_errors.append(str(e))
                    self.tracker.add_log(f"brain snapshot failed: {e}")

        brain_data_path = run_dir / "brain.json"
        brain_thread = threading.Thread(target=brain_worker, daemon=True)
        brain_thread.start()

        def update_progress(iter_no, loss, tok_s, iters_per_sec):
            progress = {
                "pct": round(min(100.0, iter_no * 100.0 / max(iters, 1)), 1),
                "iteration": iter_no, "iters": iters, "loss": loss, "tok_s": tok_s,
                "detail": f"iter {iter_no}/{iters} · loss {loss:.3f} · {tok_s:.0f} tok/s",
            }
            if iters_per_sec and iters_per_sec > 0:
                progress["eta_s"] = round(max(0.0, (iters - iter_no) / iters_per_sec), 1)
            self.tracker.update(progress=progress)

        try:
            proc = subprocess.Popen(
                cmd, cwd=str(config.ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1)
            self._proc = proc

            def reader():
                try:
                    for line in proc.stdout:
                        event_q.put(line.rstrip("\n"))
                finally:
                    event_q.put(None)

            rt = threading.Thread(target=reader, daemon=True)
            rt.start()

            done_events = False
            while True:
                scan_checkpoints()
                try:
                    line = event_q.get(timeout=0.2)
                except queue.Empty:
                    if proc.poll() is not None and not rt.is_alive():
                        break
                    continue
                if line is None:
                    done_events = True
                    break
                stripped = strip_ansi(line).strip()
                try:
                    if raw_log_path.exists() and raw_log_path.stat().st_size < 8 * 1024 * 1024:
                        with open(raw_log_path, "a") as rf:
                            rf.write(stripped[:1200] + "\n")
                except OSError:
                    pass
                if line.startswith(EVENT_PREFIX):
                    try:
                        ev = json.loads(line[len(EVENT_PREFIX):])
                    except Exception:
                        continue
                    etype = ev.get("type")
                    if etype == "stage":
                        detail = {"loading_model": "loading model weights…",
                                  "loading_data": "preparing dataset…"}.get(ev.get("stage"), ev.get("stage"))
                        self.tracker.update(progress={"pct": 0, "detail": detail})
                    elif etype == "loaded":
                        self.tracker.add_log(
                            f"loaded · train {ev.get('train_examples')} · valid {ev.get('valid_examples')}")
                    elif etype == "trainable":
                        trainable_seen = True
                        self.store.update_run(run_id, trainable_params=int(ev.get("trainable", 0)),
                                              trainable_pct=round(float(ev.get("pct", 0)), 3))
                        cur = self.tracker.snapshot() or {}
                        job_meta = dict(cur.get("meta") or {})
                        job_meta["trainable_pct"] = round(float(ev.get("pct", 0)), 3)
                        job_meta["trainable_params"] = int(ev.get("trainable", 0))
                        self.tracker.update(meta=job_meta)
                    elif etype == "train":
                        it = int(ev.get("iteration", 0))
                        loss = float(ev.get("train_loss", float("nan")))
                        tok_s = float(ev.get("tokens_per_second", 0))
                        ips = float(ev.get("iterations_per_second", 0))
                        mem = float(ev.get("peak_memory", 0))
                        if not math.isfinite(loss):
                            nan_flag = True
                            error_text = f"NaN/Inf loss at iter {it} — stopped, restored last good checkpoint"
                            self.tracker.add_log(error_text)
                            try:
                                proc.terminate()
                            except Exception:
                                pass
                            continue
                        metrics["train"].append([it, round(loss, 5), round(tok_s, 1), round(mem, 3)])
                        write_json_atomic(run_dir / "metrics.json", metrics)
                        update_progress(it, loss, tok_s, ips)
                        log = f"iter {it}/{iters}  loss {loss:.3f}  {tok_s:.0f} tok/s  {mem:.2f} GB"
                        metrics["logs"].append(log)
                        metrics["logs"] = metrics["logs"][-200:]
                        self.tracker.add_log(log)
                    elif etype == "val":
                        it = int(ev.get("iteration", 0))
                        vloss = float(ev.get("val_loss", float("nan")))
                        if math.isfinite(vloss):
                            metrics["valid"].append([it, round(vloss, 5)])
                            write_json_atomic(run_dir / "metrics.json", metrics)
                            if it <= 1:
                                self.store.update_run(run_id, initial_val_loss=round(vloss, 5))
                            self.tracker.add_log(f"val iter {it}: loss {vloss:.3f}")
                    elif etype == "error":
                        error_text = ev.get("error") or "training failed"
                    elif etype == "done":
                        pass
                else:
                    if stripped:
                        metrics["logs"].append(stripped[:300])
                        metrics["logs"] = metrics["logs"][-200:]
                        self.tracker.add_log(stripped[:300])

            try:
                rc = proc.wait(timeout=15)
            except Exception:
                proc.kill()
                rc = proc.wait()
            self._proc = None
            scan_checkpoints()
            brain_q.put(None)
            brain_thread.join(timeout=600)

            stopped = self._stop_flag.is_set()
            if stopped:
                status = "stopped"
                error_text = None
            elif nan_flag:
                status = "failed"
                if last_good_ckpt and last_good_ckpt.exists():
                    try:
                        shutil.copyfile(last_good_ckpt, adapter_dir / "adapters.safetensors")
                        error_text += f" (step {last_good_ckpt.stem.split('_')[-1]})"
                    except Exception:
                        pass
            elif rc != 0 or error_text or not metrics["train"]:
                status = "failed"
                if not error_text:
                    error_text = f"training process exited with code {rc}"
                    if not metrics["train"]:
                        error_text += " and produced no loss values"
                    tail = [l for l in metrics["logs"] if l.strip()][-3:]
                    if tail:
                        error_text += " · " + " | ".join(tail)
            else:
                status = "done"

            finished = time.time()
            train_pts = [[p[0], p[1]] for p in metrics["train"]]
            val_pts = [[p[0], p[1]] for p in metrics["valid"]]
            verdict = brain.train_verdict(train_pts, val_pts)
            # Pair validation points with real saved checkpoints; lowest val loss is the best checkpoint.
            ckpt_steps = {}
            for p in sorted(ckpt_dir.glob("step_*.safetensors")):
                m = re.match(r"step_(\d+)\.safetensors$", p.name)
                if m:
                    ckpt_steps[int(m.group(1))] = p.name
            best_ckpt = None
            for it, vloss in sorted(metrics["valid"], key=lambda x: x[1]):
                step = min(ckpt_steps, key=lambda s: abs(s - int(it))) if ckpt_steps else None
                if step is not None:
                    best_ckpt = {"step": step, "val_loss": round(float(vloss), 5),
                                 "filename": ckpt_steps[step], "reported_at": int(it)}
                    break
            metrics["checkpoints"] = [
                {"step": s, "filename": n, "val_loss": checkpoint_val_loss(s, metrics["valid"])}
                for s, n in sorted(ckpt_steps.items())
            ]
            metrics["best_checkpoint"] = best_ckpt
            metrics["finished_at"] = finished
            metrics["verdict"] = verdict
            metrics["status"] = status
            metrics["raw_log"] = "trainer.log"
            write_json_atomic(run_dir / "metrics.json", metrics)

            updates = dict(
                status=status, error=error_text, finished_at=finished,
                duration_s=round(finished - started, 1), verdict=verdict,
            )
            if train_pts:
                updates["initial_train_loss"] = train_pts[0][1]
                updates["final_train_loss"] = train_pts[-1][1]
            if val_pts:
                updates["initial_val_loss"] = val_pts[0][1]
                updates["final_val_loss"] = val_pts[-1][1]
            self.store.update_run(run_id, **updates)
            if status == "done":
                self.tracker.update(progress={
                    "pct": 100, "iteration": iters, "iters": iters,
                    "detail": f"done · {verdict.get('label', '')}"})
            self.tracker.finish(status, error_text)
        except Exception as e:
            self._proc = None
            try:
                brain_q.put(None)
            except Exception:
                pass
            self.store.update_run(run_id, status="failed", error=f"{type(e).__name__}: {e}",
                                  finished_at=time.time())
            self.tracker.finish("failed", f"{type(e).__name__}: {e}")

    def _make_brain_snapshot(self, run, brain_path, item, with_probs=False):
        step = item["step"]
        ckpt_file = Path(item["adapter_file"])
        adapter_dir = Path(run["adapter_path"])
        model_path = run["model_path"]
        # Single brain worker per run writes brain.json, so read-modify-write is safe.
        data = read_json(brain_path, {}) or {}
        data.setdefault("snapshots", [])
        data["probe_prompt"] = run.get("probe_prompt") or data.get("probe_prompt") or ""
        data["probe_system"] = (run.get("config") or {}).get("probe_system") or data.get("probe_system") or ""
        data.setdefault("base_probs", None)

        deltas = brain.normalize_deltas(brain.adapter_deltas(ckpt_file))
        snap = {
            "step": step,
            "ts": item.get("ts") or time.time(),
            "deltas": [{"layer": d["layer"], "module": d["module"],
                        "norm": round(d["norm"], 6), "n": round(d["n"], 4)} for d in deltas],
            "max_norm": round(max((d["norm"] for d in deltas), default=0.0), 6),
            "total_norm": round(math.sqrt(sum(d["norm"] ** 2 for d in deltas)), 6),
            "probs": None,
        }
        if with_probs:
            prompt = data.get("probe_prompt") or ""
            system = data.get("probe_system") or ""
            if data.get("base_probs") is None:
                base = self._probe(model_path, None, prompt, system)
                if base is not None:
                    data["base_probs"] = base
            # Build an isolated adapter dir so the probe reflects exactly this checkpoint.
            tmp_dir = Path(run["run_dir"]) / "probe" / f"step_{step:04d}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ckpt_file, tmp_dir / "adapters.safetensors")
            cfg_src = adapter_dir / "adapter_config.json"
            if cfg_src.exists():
                shutil.copyfile(cfg_src, tmp_dir / "adapter_config.json")
            try:
                probs = self._probe(model_path, tmp_dir, prompt, system)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            if probs is not None:
                snap["probs"] = probs
        snaps = [s for s in data.get("snapshots", []) if s.get("step") != step]
        snaps.append(snap)
        snaps.sort(key=lambda s: s["step"])
        data["snapshots"] = snaps
        psteps = set(data.get("snapshot_probe_steps") or [])
        if snap["probs"]:
            psteps.add(step)
        data["snapshot_probe_steps"] = sorted(psteps)
        write_json_atomic(brain_path, data)

    def _probe(self, model_path, adapter_dir, prompt, system=""):
        cmd = [config.PYTHON, "-m", "app.brain_probe", "--model", model_path,
               "--prompt", prompt, "--system", system or ""]
        if adapter_dir:
            cmd += ["--adapter-path", str(adapter_dir)]
        try:
            r = subprocess.run(cmd, cwd=str(config.ROOT), capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return None
        for line in r.stdout.splitlines():
            if line.startswith(EVENT_PREFIX):
                try:
                    ev = json.loads(line[len(EVENT_PREFIX):])
                except Exception:
                    continue
                if ev.get("event") == "done":
                    return ev.get("probs")
        return None

    # ----- fuse -----
    def start_fuse(self, run_id):
        run = self.store.get_run(run_id)
        if not run:
            raise ValueError(f"unknown run {run_id}")
        adapter_dir = Path(run["adapter_path"])
        if not (adapter_dir / "adapters.safetensors").exists():
            raise ValueError(f"{run_id} has no trained adapter yet")
        self.tracker.start("fuse", ref=run_id, label=f"Fuse {run_id}",
                           meta={"run_id": run_id})
        self._stop_flag.clear()
        threading.Thread(target=self._run_fuse, args=(run_id,), daemon=True).start()
        return self.tracker.snapshot()

    def _run_fuse(self, run_id):
        run = self.store.get_run(run_id)
        adapter_dir = Path(run["adapter_path"])
        fused_dir = config.FUSED / run_id
        if fused_dir.exists():
            shutil.rmtree(fused_dir, ignore_errors=True)
        cmd = build_fuse_cmd(run)
        error_text = None
        try:
            proc = subprocess.Popen(cmd, cwd=str(config.ROOT), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            self._proc = proc
            logs = []
            self.tracker.update(progress={"pct": 10, "detail": "loading base + adapter, fusing weights…"})
            for line in proc.stdout:
                clean = strip_ansi(line).strip()
                if clean:
                    logs.append(clean)
                    logs = logs[-60:]
                    self.tracker.add_log(clean[:300])
                    if "saving" in clean.lower() or "config" in clean.lower():
                        self.tracker.update(progress={"pct": 70, "detail": clean[:80]})
                if self._stop_flag.is_set():
                    proc.terminate()
                    break
            rc = proc.wait(timeout=30)
            self._proc = None
            if self._stop_flag.is_set():
                self.tracker.finish("stopped")
                return
            if rc != 0 or not model_has_weights(fused_dir):
                error_text = f"fuse failed (exit {rc})" + (" · " + " | ".join(logs[-2:]) if logs else "")
                self.store.update_run(run_id, error=error_text)
                self.tracker.finish("failed", error_text)
                return
            cfg = dict(run.get("config") or {})
            cfg["fused_checkpoint"] = active_checkpoint(run)
            self.store.update_run(run_id, fused_path=str(fused_dir), config=cfg)
            self.tracker.update(progress={"pct": 100, "detail": "fused model ready"})
            self.tracker.finish("done")
        except Exception as e:
            self._proc = None
            self.tracker.finish("failed", f"{type(e).__name__}: {e}")

    # ----- serve -----
    def resolve_serve_source(self, source_kind, ref):
        store = self.store
        if source_kind == "model":
            if not is_model_downloaded(ref):
                raise ValueError(f"model {ref} is not downloaded")
            return str(model_path_for_slug(ref)), None, ref
        if source_kind == "fused":
            run = store.get_run(ref)
            if not run or not run.get("fused_path") or not Path(run["fused_path"]).exists():
                raise ValueError(f"no fused model for {ref}")
            return run["fused_path"], None, f"fused {ref}"
        if source_kind == "run":
            run = store.get_run(ref)
            if not run:
                raise ValueError(f"unknown run {ref}")
            if not (Path(run["adapter_path"]) / "adapters.safetensors").exists():
                raise ValueError(f"{ref} has no adapter to serve")
            return run["model_path"], run["adapter_path"], f"{ref} adapter"
        raise ValueError("source_kind must be model, fused or run")

    def start_serve(self, source_kind, ref):
        model_path, adapter_path, label = self.resolve_serve_source(source_kind, ref)
        if self.serve_info:
            raise JobConflict("API server is already running. Stop it first.")
        self.tracker.start(
            "serve", ref=f"{source_kind}:{ref}", label=f"Serve {label}",
            meta={"source_kind": source_kind, "ref": ref, "phase": "starting",
                  "model": label})
        self._stop_flag.clear()
        self._serve_stopping = False
        threading.Thread(target=self._run_serve,
                         args=(model_path, adapter_path, label, source_kind, ref),
                         daemon=True).start()
        return self.tracker.snapshot()

    def _run_serve(self, model_path, adapter_path, label, source_kind, ref):
        internal_port = free_port()
        cmd = [config.PYTHON, "-m", "mlx_lm", "server",
               "--model", model_path, "--host", "127.0.0.1", "--port", str(internal_port),
               "--log-level", "WARNING"]
        if adapter_path:
            cmd += ["--adapter-path", adapter_path]
        server_proc = None
        proxy_proc = None
        try:
            self.tracker.update(progress={"pct": 20, "detail": "loading model into server…"})
            server_proc = subprocess.Popen(cmd, cwd=str(config.ROOT), stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, bufsize=1)
            self._serve_procs = [server_proc]

            def server_reader():
                try:
                    for line in server_proc.stdout:
                        clean = strip_ansi(line).strip()
                        if clean:
                            self.tracker.add_log(clean[:300])
                except Exception:
                    pass

            threading.Thread(target=server_reader, daemon=True).start()
            deadline = time.time() + 240
            ready = False
            while time.time() < deadline:
                if self._stop_flag.is_set() or server_proc.poll() is not None:
                    break
                if http_get_status(f"http://127.0.0.1:{internal_port}/v1/models", timeout=1) in (200, 404):
                    ready = True
                    break
                time.sleep(0.3)
            if self._stop_flag.is_set():
                self._kill_procs([server_proc])
                self.tracker.finish("stopped")
                return
            if not ready:
                tail = " | ".join((self.tracker.snapshot() or {}).get("log_tail", [])[-2:])
                raise RuntimeError("model server failed to start" + (f" · {tail}" if tail else ""))

            pub_port = free_port(8080)
            key_row = self.store.ensure_default_api_key()
            api_key = key_row["key"]
            proxy_cmd = [config.PYTHON, "-m", "app.api_proxy", "--port", str(pub_port),
                         "--upstream", f"http://127.0.0.1:{internal_port}",
                         "--db-path", str(self.store.path)]
            proxy_proc = subprocess.Popen(proxy_cmd, cwd=str(config.ROOT),
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._serve_procs = [server_proc, proxy_proc]
            if not wait_tcp(pub_port, timeout=30, proc=proxy_proc):
                raise RuntimeError("API proxy failed to start")
            status = http_get_status(
                f"http://127.0.0.1:{pub_port}/v1/models",
                headers={"Authorization": f"Bearer {api_key}"}, timeout=5)
            if status != 200:
                raise RuntimeError(f"API proxy health check failed (HTTP {status})")

            self.serve_info = {
                "url": f"http://127.0.0.1:{pub_port}/v1",
                "base_url": f"http://127.0.0.1:{pub_port}",
                "public_port": pub_port,
                "api_key": api_key,
                "api_key_id": key_row["id"],
                "model": "crucible",
                "label": label,
                "source_kind": source_kind,
                "ref": ref,
                "started_at": time.time(),
            }
            meta = dict((self.tracker.snapshot() or {}).get("meta") or {})
            meta.update({"phase": "running", "serve": copy.deepcopy(self.serve_info)})
            self.tracker.update(meta=meta, progress={
                "pct": 100, "detail": f"serving on 127.0.0.1:{pub_port}"})

            # Monitor until stopped or a process dies.
            while not self._stop_flag.is_set():
                if server_proc.poll() is not None or proxy_proc.poll() is not None:
                    break
                time.sleep(0.5)
            if self._stop_flag.is_set() or self._serve_stopping:
                self._kill_procs([proxy_proc, server_proc])
                self.serve_info = None
                self.tracker.finish("done")
            else:
                self._kill_procs([proxy_proc, server_proc])
                self.serve_info = None
                self.tracker.finish("failed", "model server or API proxy exited unexpectedly")
        except Exception as e:
            self._kill_procs([p for p in (proxy_proc, server_proc) if p is not None])
            self.serve_info = None
            self.tracker.finish("failed", str(e))

    @staticmethod
    def _kill_procs(procs):
        for p in procs:
            if p is None:
                continue
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in procs:
            if p is None:
                continue
            try:
                p.wait(timeout=6)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def stop_serve(self):
        cur = self.tracker.snapshot()
        if not cur or cur.get("kind") != "serve" or cur.get("status") != "running":
            return False
        self._serve_stopping = True
        self._stop_flag.set()
        self._kill_procs(self._serve_procs)
        self.serve_info = None
        return True

    # ----- generic stop -----
    def request_stop(self):
        cur = self.tracker.snapshot()
        if not cur or cur.get("status") != "running":
            return False
        if cur.get("kind") == "serve":
            return self.stop_serve()
        self._stop_flag.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            def killer():
                time.sleep(5)
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            threading.Thread(target=killer, daemon=True).start()
        return True
