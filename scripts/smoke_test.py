#!/usr/bin/env python3
"""End-to-end acceptance smoke test for Crucible.

Runs the full local flow against a live Crucible server on 127.0.0.1:7860
(starting one itself if none is reachable):
  default 0.5B model -> generated test dataset upload -> 40-iteration LoRA training
  -> real loss + brain snapshots + proof manifest verified -> checkpoint switch
  -> base vs adapter evaluation -> refine (+10 iters) -> fuse
  -> key-protected local API -> curl reply -> API tester probe (200/401/offline)
  -> portable bundle export + PEFT adapter verification -> remove fused copy
  -> serve a base model with no run -> stop API.

Uses only the Python standard library. Run with:
    .venv/bin/python scripts/smoke_test.py
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 7860
PYTHON = ROOT / ".venv" / "bin" / "python"
SMOKE_SYSTEM = "You are a coffee shop assistant. Reply in one short line and quote prices in rupees."


class SmokeFailure(RuntimeError):
    pass


class Client:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, method, path, body=None, headers=None, timeout=180, raw_url=None):
        url = raw_url or (self.base + path)
        data = None
        hdrs = dict(headers or {})
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise SmokeFailure(f"{method} {path} -> HTTP {e.code}: {detail}")
        except Exception as e:
            raise SmokeFailure(f"{method} {path} failed: {type(e).__name__}: {e}")
        if not text:
            return {}
        try:
            return json.loads(text)
        except Exception:
            raise SmokeFailure(f"{method} {path} returned non-JSON: {text[:200]}")

    def get(self, path, **kw):
        return self.call("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, body or {}, **kw)


def say(ok, name, detail=""):
    mark = "PASS" if ok else "FAIL"
    line = f"[{mark}] {name}"
    if detail:
        line += f" — {detail}"
    print(line, flush=True)
    if not ok:
        raise SmokeFailure(f"{name}: {detail}")


def info(msg):
    print(f"       {msg}", flush=True)


def server_alive(base):
    try:
        with urllib.request.urlopen(base + "/api/health", timeout=2) as r:
            return json.loads(r.read().decode()).get("ok") is True
    except Exception:
        return False


def start_server(port, log_path):
    cmd = [str(PYTHON), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            log.close()
            raise SmokeFailure(f"server exited early; see {log_path}")
        if server_alive(base):
            return proc, log
        time.sleep(0.4)
    proc.terminate()
    raise SmokeFailure(f"server did not become healthy within 60s; see {log_path}")


def port_open(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def wait_while(predicate, timeout, what, every=1.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(every)
    raise SmokeFailure(f"timed out after {timeout}s waiting for {what}")


def job_of(state):
    return state.get("job") or {}


def ensure_idle(client, timeout=900):
    """Wait for any running job to finish and stop a leftover API server."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = client.get("/api/state")
        job = job_of(st)
        if st.get("serve"):
            info("stopping a leftover API server before starting")
            client.post("/api/serve/stop")
            time.sleep(1.0)
            continue
        if job.get("status") == "running":
            info(f"waiting for existing job '{job.get('label')}' to finish…")
            time.sleep(2.5)
            continue
        return st
    raise SmokeFailure("a job kept running for too long; stop it and retry")


def ensure_model(client, state):
    models = {m["slug"]: m for m in state.get("models", [])}
    slug = "qwen2.5-0.5b-instruct-4bit"
    default = state.get("default_model") or slug
    # Prefer the default catalog model if it is the 0.5B one; otherwise use the 0.5B entry.
    m = models.get(default) or models.get(slug)
    if not m:
        raise SmokeFailure("default 0.5B model missing from catalog")
    slug = m["slug"]
    if m.get("downloaded"):
        say(True, "default model available locally", f"{m['label']} · {m.get('local_size_gb')} GB")
        return slug
    info(f"downloading {m['repo']} (not present locally)…")
    client.post("/api/models/download", {"repo": m["repo"]})
    wait_while(lambda: (lambda s: s if job_of(s).get("status") in ("done", "failed", "stopped") else None)(
        client.get("/api/state")), 900, "model download", every=2.0)
    st = client.get("/api/state")
    job = job_of(st)
    if job.get("status") != "done":
        raise SmokeFailure(f"model download ended as {job.get('status')}: {job.get('error')}")
    m2 = next((x for x in st.get("models", []) if x["slug"] == slug), None)
    say(bool(m2 and m2.get("downloaded")), "default model downloaded", slug)
    return slug


def upload_sample(client):
    items = [
        ("What does a filter coffee cost?", "A filter coffee costs ₹60."),
        ("Do you have cold brew?", "Yes, cold brew is ₹140."),
        ("What time do you open?", "We open at 8 am every day."),
        ("Do you sell tea?", "Yes, masala chai is ₹30."),
        ("Is there a discount on 5 coffees?", "Yes, 5 coffees get ₹20 off."),
        ("Do you deliver?", "Yes, delivery is free within 3 km."),
        ("What is the closing time?", "We close at 9 pm."),
        ("Do you have decaf?", "Yes, decaf Americano is ₹120."),
        ("Can I pay by card?", "Yes, cards and UPI are accepted."),
        ("Do you have snacks?", "Yes, veg puff is ₹35."),
    ]
    rows = []
    for i in range(30):
        q, a = items[i % len(items)]
        rows.append({"messages": [
            {"role": "system", "content": SMOKE_SYSTEM},
            {"role": "user", "content": q if i < len(items) else f"{q} (question {i + 1})"},
            {"role": "assistant", "content": a},
        ]})
    expected = len(rows)
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ds = client.post("/api/datasets", {
        "name": "Smoke Coffee Shop",
        "filename": "smoke-coffee-shop.jsonl",
        "content": content,
    })
    report = ds.get("report") or {}
    say(ds.get("rows", 0) == expected and ds.get("valid_rows", 0) >= 1, "test dataset uploaded & validated",
        f"{ds['id']} · {ds['rows']} rows → {ds['train_rows']} train / {ds['valid_rows']} held-out")
    say(report.get("with_system") == expected, "system prompt kept on every dataset row",
        f"{report.get('with_system')}/{expected} rows with system message")
    info(f"validation report: total={report.get('total', '?')} valid={report.get('valid', '?')} "
         f"with_system={report.get('with_system', '?')} "
         f"duplicates_dropped={report.get('dropped_duplicates', '?')} "
         f"invalid_dropped={report.get('dropped_invalid', '?')} "
         f"empty_dropped={report.get('dropped_empty', '?')}")
    return ds


def poll_run(client, run_id, timeout=900):
    seen_pct = -1
    while True:
        st = client.get("/api/state")
        job = job_of(st)
        if job.get("kind") == "train" and job.get("ref") == run_id:
            pct = int((job.get("progress") or {}).get("pct") or 0)
            if pct >= seen_pct + 20:
                seen_pct = pct
                info(f"training… {pct}% — {(job.get('progress') or {}).get('detail') or ''}")
            if job.get("status") in ("failed", "stopped") and job.get("error"):
                raise SmokeFailure(f"training job {job['status']}: {job['error']}")
        run = client.get(f"/api/runs/{run_id}")
        if run.get("status") in ("done", "failed", "stopped"):
            return run
        time.sleep(1.5)


def check_loss(run):
    metrics = run.get("metrics") or {}
    train_pts = metrics.get("train") or []
    valid_pts = metrics.get("valid") or []
    logs = metrics.get("logs") or []
    say(len(train_pts) >= 5, "real training loss logged",
        f"{len(train_pts)} points · " + " ".join(
            f"it{p[0]}={p[1]:.3f}" for p in (train_pts[:2] + train_pts[-2:])))
    say(len(valid_pts) >= 2, "real validation loss logged",
        f"{len(valid_pts)} evals · " + " ".join(f"it{p[0]}={p[1]:.3f}" for p in (valid_pts[:1] + valid_pts[-1:])))
    log_rx = re.compile(r"iter\s+\d+/\d+\s+loss", re.I)
    log_example = next((str(x) for x in logs if log_rx.search(str(x))), "")
    say(bool(log_example), "trainer log captured",
        f"{len(logs)} raw log lines · e.g. “{log_example}”")
    first, last = train_pts[0][1], train_pts[-1][1]
    say(last < first, "final loss < initial loss", f"{first:.4f} → {last:.4f} ({(1 - last / first) * 100:.1f}% lower)")
    verdict = run.get("verdict") or {}
    say(bool(verdict.get("label")), "verdict computed", f"{verdict.get('code')} · {verdict.get('label')}")
    adapter = Path(run["adapter_path"]) / "adapters.safetensors"
    size = adapter.stat().st_size if adapter.exists() else 0
    say(size > 50_000, "adapter file written & non-empty", f"{adapter.name} · {size / 1024:.0f} KB")


def check_brain(client, run):
    b = client.get(f"/api/runs/{run['id']}/brain")
    snaps = b.get("snapshots") or []
    say(len(snaps) >= 3, "brain snapshots saved", f"{len(snaps)} real checkpoints at steps {[s['step'] for s in snaps]}")
    for s in snaps:
        if not s.get("deltas"):
            raise SmokeFailure(f"snapshot at step {s.get('step')} has no deltas")
    say(all(len(s["deltas"]) == b.get("trained_modules") for s in snaps),
        "each snapshot measures every trained LoRA module",
        f"{b.get('trained_modules')} of {b.get('total_modules')} modules across {len(b.get('trained_layers') or [])} layers")
    key = lambda s: {(d["layer"], d["module"]): d["norm"] for d in s["deltas"]}
    first_map, last_map = key(snaps[0]), key(snaps[-1])
    changed = [k for k in first_map if abs(last_map.get(k, 0) - first_map[k]) > 1e-6]
    max_delta = max((abs(last_map.get(k, 0) - first_map[k]) for k in first_map), default=0)
    say(len(changed) >= max(1, len(first_map) // 2), "module deltas change across checkpoints",
        f"{len(changed)}/{len(first_map)} modules changed · max Δnorm {max_delta:.4f}")
    base_probs = b.get("base_probs") or []
    say(len(base_probs) == 5, "base top-5 next-token probs from real forward pass",
        ", ".join(f"{p['token']}={p['prob']:.3f}" for p in base_probs[:3]))
    say(b.get("probe_system") == SMOKE_SYSTEM, "brain probe kept the dataset system prompt",
        f"probe_system: “{(b.get('probe_system') or '')[:56]}”")
    probed = [s for s in snaps if s.get("probs")]
    say(len(probed) >= 2, "adapter top-5 probs probed at checkpoints",
        f"steps {[s['step'] for s in probed]} · prompt: “{(b.get('probe_prompt') or '')[:48]}”")

    def differs(probs):
        if [p["token"] for p in probs[:1]] != [p["token"] for p in base_probs[:1]]:
            return True
        return any(abs(a["prob"] - c["prob"]) > 0.005 for a, c in zip(probs, base_probs))

    differing = [s["step"] for s in probed if differs(s["probs"])]
    say(bool(differing), "adapter next-token probs differ from base",
        f"steps {differing} · last adapter top-1: {probed[-1]['probs'][0]['token']}={probed[-1]['probs'][0]['prob']:.3f}")
    return b


def check_eval(client, run):
    valid = client.get(f"/api/runs/{run['id']}/valid?limit=3").get("valid") or []
    say(len(valid) >= 1, "held-out validation prompts available", f"{len(valid)} loaded from valid.jsonl")
    say(valid[0].get("system") == SMOKE_SYSTEM, "held-out prompts keep their system prompt",
        f"system: “{(valid[0].get('system') or '')[:56]}”")
    prompts = [v["prompt"] for v in valid[:2]]
    res = client.post("/api/evaluate", {"run_id": run["id"], "prompts": prompts, "max_tokens": 80, "temperature": 0.0})
    rows = res.get("results") or []
    say(bool(rows) and all(r.get("system") == SMOKE_SYSTEM for r in rows),
        "evaluation passes each held-out system prompt to the worker",
        f"{sum(1 for r in rows if r.get('system') == SMOKE_SYSTEM)}/{len(rows)} results kept it")
    differing = [r for r in rows if r["base"].strip() != r["adapter"].strip()]
    say(len(differing) >= 1, "base vs adapter outputs differ on held-out prompt(s)",
        f"{len(differing)}/{len(rows)} prompts differ")
    r0 = rows[0]
    info(f"prompt : {r0['prompt'][:80]}")
    info(f"base   : {' '.join(r0['base'].split())[:110]}")
    info(f"adapter: {' '.join(r0['adapter'].split())[:110]}")
    return rows


def check_fuse(client, run):
    client.post(f"/api/runs/{run['id']}/fuse")
    st = wait_while(lambda: (lambda s: s if job_of(s).get("kind") == "fuse" and job_of(s).get("status") in ("done", "failed") else None)(
        client.get("/api/state")), 600, "fuse job", every=1.5)
    job = job_of(st)
    if job.get("status") != "done":
        raise SmokeFailure(f"fuse failed: {job.get('error')}")
    detail = client.get(f"/api/runs/{run['id']}")
    fused_dir = Path(detail.get("fused_path") or "")
    weights = list(fused_dir.glob("*.safetensors")) if fused_dir.exists() else []
    total_mb = sum(p.stat().st_size for p in weights) / 1e6 if weights else 0
    say(detail.get("fused_exists") and total_mb > 10, "adapter fused into a standalone model",
        f"{fused_dir.name} · {len(weights)} safetensors · {total_mb:.0f} MB")
    return detail


def check_serve(client, run):
    client.post("/api/serve/start", {"source_kind": "fused", "ref": run["id"]})
    st = wait_while(lambda: (lambda s: s if s.get("serve") or (job_of(s).get("kind") == "serve" and job_of(s).get("status") == "failed") else None)(
        client.get("/api/state")), 300, "local API server", every=1.0)
    if not st.get("serve"):
        raise SmokeFailure(f"API server failed to start: {job_of(st).get('error')} · {job_of(st).get('log_tail')}")
    serve = st["serve"]
    say(True, "local API server started", f"{serve['url']} · model id '{serve['model']}' · key {serve['api_key'][:10]}…")
    key = serve["api_key"]
    chat_url = serve["url"] + "/chat/completions"
    payload = {
        "model": "crucible",
        "messages": [{"role": "user", "content": "2 inch PVC pipe ka price kya hai? Answer in one short line."}],
        "temperature": 0.0,
        "max_tokens": 64,
    }

    # 1) No key -> 401
    code = None
    try:
        req = urllib.request.Request(chat_url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=30)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception as e:
        code = str(e)
    say(code == 401, "API rejects requests without the key", f"HTTP {code}")

    # 2) /v1/models advertises the friendly id
    models = client.call("GET", None, raw_url=serve["url"] + "/models", headers={"Authorization": f"Bearer {key}"})
    ids = [m.get("id") for m in (models.get("data") or [])]
    say(ids == ["crucible"], "GET /v1/models lists 'crucible'", str(ids))

    # 3) curl chat completion
    curl = shutil.which("curl")
    say(bool(curl), "curl available")
    body_file = Path(tempfile.mkstemp(prefix="crucible-smoke-", suffix=".json")[1])
    try:
        proc = subprocess.run(
            [curl, "-sS", "--max-time", "180", "-X", "POST", chat_url,
             "-H", f"Authorization: Bearer {key}", "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, timeout=200)
        raw = proc.stdout
        body_file.write_text(raw)
        data = json.loads(raw) if raw.strip() else {}
    except Exception as e:
        raise SmokeFailure(f"curl request failed: {e} · stderr={proc.stderr[:200] if 'proc' in dir() else ''}")
    reply = ""
    try:
        reply = data["choices"][0]["message"]["content"]
    except Exception:
        pass
    say(proc.returncode == 0 and bool(reply.strip()), "curl reply from served model",
        f"“{' '.join(reply.split())[:140]}”")

    # 4) In-app test endpoint
    t = client.post("/api/serve/test", timeout=200)
    say(bool(t.get("ok")) and bool((t.get("reply") or "").strip()), "in-app API test passed",
        f"{t.get('ms')} ms · “{' '.join((t.get('reply') or '').split())[:90]}”")

    # 5) Stop
    old_host_port = (serve["public_port"])
    client.post("/api/serve/stop")
    wait_while(lambda: (lambda s: s if not s.get("serve") and job_of(s).get("status") != "running" else None)(
        client.get("/api/state")), 30, "API server stop", every=0.5)
    time.sleep(0.8)
    say(not port_open("127.0.0.1", old_host_port), "API server stopped & port released", f"127.0.0.1:{old_host_port} closed")


def check_proof(client, run):
    p = client.get(f"/api/runs/{run['id']}/proof")
    say(bool(p.get("all_ok")), "proof manifest verified on disk",
        f"{len(p.get('artifacts') or [])} artifacts · {p.get('total_bytes', 0) / 1e6:.1f} MB · checks {sum(1 for v in (p.get('checks') or {}).values() if v)}/{len(p.get('checks') or {})}")
    cmds = p.get("commands") or {}
    say("app.train_worker" in (cmds.get("train") or "") and "--rank" in (cmds.get("train") or "")
        and "--grad-accumulation-steps" in (cmds.get("train") or ""),
        "exact trainer command recorded", (cmds.get("train") or "")[:150] + "…")
    raw = p.get("logs") or {}
    say(bool(raw.get("raw_first")) and "trainer.log" in (raw.get("raw_file") or ""),
        "raw trainer log samples captured", f"{raw.get('raw_total_lines')} lines from {raw.get('raw_file')}")
    art = p.get("artifacts") or []
    say(all(len(a.get("sha256") or "") == 64 for a in art) and any(a["group"] == "adapter" for a in art),
        "every artifact has a fresh SHA-256", f"{sum(1 for a in art if len(a.get('sha256') or '') == 64)} files hashed")
    return p


def check_checkpoint_switch(client, run):
    saved = run.get("checkpoints_saved") or []
    say(len(saved) >= 3, "saved checkpoints + best validation checkpoint recorded",
        f"steps {[c['step'] for c in saved]} · best step {(run.get('best_checkpoint') or {}).get('step')} "
        f"(val {((run.get('best_checkpoint') or {}).get('val_loss'))})")
    best = run.get("best_checkpoint")
    if not best:
        raise SmokeFailure("no best checkpoint recorded")
    d = client.post(f"/api/runs/{run['id']}/checkpoint", {"step": best["step"]})
    say(str(d.get("active_checkpoint")) == str(best["step"]), "active checkpoint switched to best validation",
        f"active={d.get('active_checkpoint')}")
    d = client.post(f"/api/runs/{run['id']}/checkpoint", {"step": "final"})
    say(str(d.get("active_checkpoint")) == "final", "active checkpoint switched back to final",
        f"active={d.get('active_checkpoint')}")
    return d


def check_refine(client, run, cleanup_runs):
    res = client.post(f"/api/runs/{run['id']}/resume", {"iters": 10, "learning_rate": 5e-5})
    child = res.get("run") or {}
    child_id = child.get("id")
    if not child_id:
        raise SmokeFailure(f"resume returned no run: {res}")
    cleanup_runs.append(child_id)
    say(True, "refine/continue training started", f"{child_id} · resumed_from {run['id']} · +10 iters")
    r2 = poll_run(client, child_id)
    say(r2.get("status") == "done", "refined run finished", f"{r2.get('duration_s')}s · status {r2.get('status')}")
    saved = run.get("checkpoints_saved") or []
    expected_step = max((c["step"] for c in saved), default=int((run.get("config") or {}).get("iters") or 0))
    say(r2.get("resumed_from") == run["id"] and str(r2.get("resumed_from_step")) == str(expected_step),
        "refined run is linked to the latest saved checkpoint",
        f"resumed_from={r2.get('resumed_from')} step={r2.get('resumed_from_step')} (latest={expected_step}) · iters={r2.get('iters')}")
    say(bool((r2.get("metrics") or {}).get("train")), "refined run logged real loss",
        f"{len((r2.get('metrics') or {}).get('train') or [])} points")
    return r2


def check_serve(client, run):
    client.post("/api/serve/start", {"source_kind": "fused", "ref": run["id"]})
    st = wait_while(lambda: (lambda s: s if s.get("serve") or (job_of(s).get("kind") == "serve" and job_of(s).get("status") == "failed") else None)(
        client.get("/api/state")), 300, "local API server", every=1.0)
    if not st.get("serve"):
        raise SmokeFailure(f"API server failed to start: {job_of(st).get('error')} · {job_of(st).get('log_tail')}")
    serve = st["serve"]
    say(True, "local API server started", f"{serve['url']} · model id '{serve['model']}' · key {serve['api_key'][:10]}…")
    key = serve["api_key"]
    chat_url = serve["url"] + "/chat/completions"
    payload = {
        "model": "crucible",
        "messages": [{"role": "user", "content": "2 inch PVC pipe ka price kya hai? Answer in one short line."}],
        "temperature": 0.0,
        "max_tokens": 64,
    }

    # 1) No key -> 401
    code = None
    try:
        req = urllib.request.Request(chat_url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=30)
        code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    except Exception as e:
        code = str(e)
    say(code == 401, "API rejects requests without the key", f"HTTP {code}")

    # 2) /v1/models advertises the friendly id
    models = client.call("GET", None, raw_url=serve["url"] + "/models", headers={"Authorization": f"Bearer {key}"})
    ids = [m.get("id") for m in (models.get("data") or [])]
    say(ids == ["crucible"], "GET /v1/models lists 'crucible'", str(ids))

    # 3) curl chat completion
    curl = shutil.which("curl")
    say(bool(curl), "curl available")
    body_file = Path(tempfile.mkstemp(prefix="crucible-smoke-", suffix=".json")[1])
    try:
        proc = subprocess.run(
            [curl, "-sS", "--max-time", "180", "-X", "POST", chat_url,
             "-H", f"Authorization: Bearer {key}", "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, timeout=200)
        raw = proc.stdout
        body_file.write_text(raw)
        data = json.loads(raw) if raw.strip() else {}
    except Exception as e:
        raise SmokeFailure(f"curl request failed: {e} · stderr={proc.stderr[:200] if 'proc' in dir() else ''}")
    reply = ""
    try:
        reply = data["choices"][0]["message"]["content"]
    except Exception:
        pass
    say(proc.returncode == 0 and bool(reply.strip()), "curl reply from served model",
        f"“{' '.join(reply.split())[:140]}”")
    say(data.get("model") == "crucible", "non-streaming response reports model 'crucible'", str(data.get("model")))

    # 4) In-app test endpoint
    t = client.post("/api/serve/test", timeout=200)
    say(bool(t.get("ok")) and bool((t.get("reply") or "").strip()), "in-app API test passed",
        f"{t.get('ms')} ms · “{' '.join((t.get('reply') or '').split())[:90]}”")

    # 5) Per-key saved system prompt: create a key, list it masked, probe through it, update live.
    made = client.post("/api/keys", {"label": "smoke system key", "system_prompt": SMOKE_SYSTEM})
    extra_key, extra_id = made.get("key"), made.get("id")
    if not extra_key or not extra_id:
        raise SmokeFailure(f"key creation failed: {made}")
    try:
        keys = client.get("/api/keys").get("keys") or []
        listed = next((k for k in keys if k.get("id") == extra_id), None)
        say(bool(listed) and listed.get("system_prompt") == SMOKE_SYSTEM and extra_key not in json.dumps(keys),
            "per-key system prompt saved and raw key masked in list",
            f"key {listed.get('key_masked') if listed else 'missing'} · prompt kept")
        pk = client.post("/api/serve/probe", {"url": chat_url, "api_key": extra_key, "model": "crucible",
                                              "prompt": "Say hello in one short line.", "temperature": 0.0,
                                              "max_tokens": 40}, timeout=200)
        say(pk.get("http_status") == 200 and pk.get("ok") and bool((pk.get("reply") or "").strip()),
            "key with saved system prompt authenticates through the proxy",
            f"{pk.get('ms')} ms · “{' '.join((pk.get('reply') or '').split())[:70]}”")
        upd = client.call("PATCH", f"/api/keys/{extra_id}", {"system_prompt": "Answer in one word."})
        say(upd.get("system_prompt") == "Answer in one word.", "per-key system prompt updates live", upd.get("key_masked", ""))
    finally:
        try:
            client.call("DELETE", f"/api/keys/{extra_id}")
        except Exception:
            pass

    # 6) API tester probe endpoint
    pr = client.post("/api/serve/probe", {"url": chat_url, "api_key": key, "model": "crucible",
                                          "prompt": "What is the price of 2 inch PVC pipe?", "temperature": 0.1,
                                          "max_tokens": 60}, timeout=200)
    say(pr.get("http_status") == 200 and pr.get("ok"), "probe with the real key returns HTTP 200",
        f"{pr.get('ms')} ms · model {pr.get('response_model')} · “{' '.join((pr.get('reply') or '').split())[:80]}”")
    say(pr.get("response_model") == "crucible", "probe reports response model 'crucible'", str(pr.get("response_model")))
    preview = json.dumps(pr.get("request_preview") or {})
    say(key not in preview and "Bearer crk_" in preview, "request preview masks the API key", "key not present in preview")
    bad = client.post("/api/serve/probe", {"url": chat_url, "api_key": "crk_wrong_key", "prompt": "hi", "max_tokens": 16})
    say(bad.get("http_status") == 401 and not bad.get("ok"), "probe with a wrong key gets a real HTTP 401",
        f"HTTP {bad.get('http_status')} · {str(bad.get('error'))[:70]}")
    empty = client.post("/api/serve/probe", {"url": chat_url, "api_key": "", "prompt": "hi", "max_tokens": 16})
    say(empty.get("http_status") == 401 and not empty.get("ok"), "probe with an empty key gets a real HTTP 401",
        f"HTTP {empty.get('http_status')}")
    try:
        client.post("/api/serve/probe", {"url": "http://example.com/v1/chat/completions", "api_key": "x", "prompt": "hi"})
        say(False, "probe refuses non-loopback hosts", "call unexpectedly succeeded")
    except SmokeFailure as e:
        say("only sends requests to this machine" in str(e), "probe refuses non-loopback hosts", str(e)[-90:])
    off = client.post("/api/serve/probe", {"url": "http://127.0.0.1:18099/v1/chat/completions", "api_key": "x", "prompt": "hi", "max_tokens": 16})
    say(off.get("http_status") is None and not off.get("ok") and bool(off.get("error")),
        "probe against a closed loopback port returns a real connection error", str(off.get("error"))[:80])

    # 6) Stop
    old_host_port = (serve["public_port"])
    client.post("/api/serve/stop")
    wait_while(lambda: (lambda s: s if not s.get("serve") and job_of(s).get("status") != "running" else None)(
        client.get("/api/state")), 30, "API server stop", every=0.5)
    time.sleep(0.8)
    say(not port_open("127.0.0.1", old_host_port), "API server stopped & port released", f"127.0.0.1:{old_host_port} closed")


def check_bundle(client, run):
    info = client.post(f"/api/runs/{run['id']}/export", {}, timeout=300)
    say(info.get("ok") and info.get("includes_fused_model") and info.get("includes_peft_adapter"),
        "portable bundle built", f"{info.get('filename')} · {info.get('size_bytes', 0) / 1e6:.1f} MB · {info.get('file_count')} files")
    zr = urllib.request.urlopen(client.base + info["download_url"], timeout=120)
    raw = zr.read()
    import hashlib, io, zipfile
    say(hashlib.sha256(raw).hexdigest() == info["sha256"], "bundle download SHA-256 matches", info["sha256"][:16] + "…")
    zf = zipfile.ZipFile(io.BytesIO(raw))
    names = set(zf.namelist())
    need = ["MANIFEST.json", "README.md", "mlx/config.json", "adapter/adapters.safetensors",
            "data/train.jsonl", "data/valid.jsonl", "training/trainer.log", "training/proof.json",
            "training/reproduce.sh", "mac/serve_mac.sh", "gpu/RUN_ON_GPU.md", "gpu/merge_adapter.py",
            "gpu/train_peft.py", "gpu/chat_peft.py", "gpu/adapter/adapter_model.safetensors",
            "gpu/adapter/adapter_config.json"]
    missing = [n for n in need if n not in names]
    say(not missing, "bundle contains MLX model, adapter, data, logs, Mac + GPU scripts", f"{len(names)} entries" + (f" · missing {missing}" if missing else ""))
    say(not any("/.cache/" in n or n.endswith("/.DS_Store") for n in names), "bundle excludes .cache and .DS_Store", "clean")
    man = json.loads(zf.read("MANIFEST.json"))
    bad = [f["path"] for f in man["files"] if hashlib.sha256(zf.read(f["path"])).hexdigest() != f["sha256"]]
    say(not bad and len(man["files"]) == len(names) - 1, "MANIFEST.json hashes match every file",
        f"{len(man['files'])} files verified")
    gpu_cfg = json.loads(zf.read("gpu/adapter/adapter_config.json"))
    say(gpu_cfg.get("peft_type") == "LORA" and gpu_cfg.get("r") == 8 and gpu_cfg.get("lora_alpha") == 160.0,
        "PEFT adapter config converted (rank 8 · alpha 160)", str(gpu_cfg.get("base_model_name_or_path")))
    return info


def check_remove_fused(client, run):
    res = client.call("DELETE", f"/api/runs/{run['id']}/fused")
    say(res.get("ok") and (res.get("freed_bytes") or 0) > 100_000_000, "fused copy removed safely",
        f"freed {res.get('freed_bytes', 0) / 1e6:.0f} MB")
    d = client.get(f"/api/runs/{run['id']}")
    say(not d.get("fused_exists") and d.get("adapter_exists"), "adapter, checkpoints and proof kept after removing fused copy",
        f"adapter_exists={d.get('adapter_exists')} · fused_exists={d.get('fused_exists')}")


def check_base_serve(client, slug):
    client.post("/api/serve/start", {"source_kind": "model", "ref": slug})
    st = wait_while(lambda: (lambda s: s if s.get("serve") or (job_of(s).get("kind") == "serve" and job_of(s).get("status") == "failed") else None)(
        client.get("/api/state")), 300, "base model API server", every=1.0)
    if not st.get("serve"):
        raise SmokeFailure(f"base model server failed to start: {job_of(st).get('error')}")
    serve = st["serve"]
    say(serve.get("source_kind") == "model", "base model served without any run/adapter", f"{serve.get('label')} · {serve['url']}")
    pr = client.post("/api/serve/probe", {"url": serve["url"] + "/chat/completions", "api_key": serve["api_key"],
                                          "model": "crucible", "prompt": "Say hello in one short sentence.",
                                          "temperature": 0.2, "max_tokens": 40}, timeout=200)
    say(pr.get("http_status") == 200 and pr.get("ok") and pr.get("response_model") == "crucible",
        "base model probe returns HTTP 200 as 'crucible'", f"{pr.get('ms')} ms · “{' '.join((pr.get('reply') or '').split())[:80]}”")
    client.post("/api/serve/stop")
    wait_while(lambda: (lambda s: s if not s.get("serve") and job_of(s).get("status") != "running" else None)(
        client.get("/api/state")), 30, "API server stop", every=0.5)


def main():
    ap = argparse.ArgumentParser(description="Crucible end-to-end smoke test")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CRUCIBLE_PORT", DEFAULT_PORT)))
    ap.add_argument("--url", default=None, help="use an already running server at this URL")
    ap.add_argument("--no-spawn", action="store_true", help="never start a server; require one to be running")
    ap.add_argument("--cleanup", action="store_true", help="delete the runs and uploaded dataset created by this test")
    args = ap.parse_args()

    base = (args.url or f"http://127.0.0.1:{args.port}").rstrip("/")
    client = Client(base)
    spawned_proc, spawned_log, log_path = None, None, None
    started = time.time()

    cleanup_runs, cleanup_datasets = [], []
    print(f"Crucible smoke test → {base}\n", flush=True)
    try:
        if not server_alive(base):
            if args.no_spawn:
                raise SmokeFailure(f"no Crucible server responding at {base}")
            log_path = Path(tempfile.gettempdir()) / f"crucible-smoke-server-{args.port}.log"
            info(f"starting a temporary Crucible server ({log_path})…")
            spawned_proc, spawned_log = start_server(args.port, log_path)
        else:
            info("using the already running Crucible server")

        st = ensure_idle(client)
        slug = ensure_model(client, st)
        ds = upload_sample(client)
        cleanup_datasets.append(ds["id"])

        cfg = {"model": slug, "dataset_id": ds["id"], "iters": 40, "learning_rate": 1e-4,
               "num_layers": 8, "batch_size": 1, "max_seq_length": 512,
               "rank": 8, "grad_accumulation_steps": 1, "seed": 0}
        plan = client.post("/api/train/preflight", cfg)
        say(bool(plan.get("can_start")), "preflight plan ready",
            f"{plan['config']['iters']} iters · save every {plan['config']['save_every']} · rank {plan['trainable'].get('rank')} · "
            f"{plan['stats']['train_rows']} train / {plan['stats']['valid_rows']} valid rows · "
            f"{plan['ram']['estimated_gb']} GB est. RAM · {plan['trainable']['pct']}% trainable · est {plan.get('time_est', {}).get('seconds_min')}–{plan.get('time_est', {}).get('seconds_max')}s")
        say(plan["stats"].get("with_system") == ds["rows"], "preflight counts rows with system prompts",
            f"{plan['stats'].get('with_system')}/{ds['rows']}")
        for w in (plan.get("warnings") or []):
            info(f"warning: {w}")
        started_run = client.post("/api/train/start", cfg)
        run_id = started_run["run"]["id"]
        cleanup_runs.append(run_id)
        say(True, "training started", f"{run_id} · 40 iters · rank 8")
        run = poll_run(client, run_id)
        say(run.get("status") == "done", "training finished", f"{run.get('duration_s')}s · status {run.get('status')}")
        check_loss(run)
        check_brain(client, run)
        check_proof(client, run)
        run = check_checkpoint_switch(client, run)
        check_eval(client, run)
        check_refine(client, run, cleanup_runs)
        run = check_fuse(client, run)
        check_serve(client, run)
        info_bundle = check_bundle(client, run)
        check_remove_fused(client, run)
        check_base_serve(client, slug)

        print(f"\nSMOKE TEST PASSED in {time.time() - started:.1f}s — run {run_id} kept in data/runs/{run_id}", flush=True)
        return 0
    except SmokeFailure as e:
        print(f"\nSMOKE TEST FAILED: {e}", flush=True)
        # Best-effort cleanup: stop a running API server we started.
        try:
            if server_alive(base) and client.get("/api/state").get("serve"):
                client.post("/api/serve/stop")
        except Exception:
            pass
        return 1
    finally:
        if args.cleanup and server_alive(base):
            try:
                if client.get("/api/state").get("serve"):
                    client.post("/api/serve/stop")
                    time.sleep(1.0)
                for rid in cleanup_runs:
                    try:
                        client.call("DELETE", f"/api/runs/{rid}")
                        info(f"cleanup: deleted run {rid}")
                    except Exception as e:
                        info(f"cleanup: could not delete run {rid}: {e}")
                for did in cleanup_datasets:
                    try:
                        client.call("DELETE", f"/api/datasets/{did}")
                        info(f"cleanup: deleted dataset {did}")
                    except Exception as e:
                        info(f"cleanup: could not delete dataset {did}: {e}")
            except Exception as e:
                info(f"cleanup failed: {e}")
        if spawned_proc is not None:
            try:
                spawned_proc.terminate()
                spawned_proc.wait(timeout=8)
            except Exception:
                try:
                    spawned_proc.kill()
                except Exception:
                    pass
            if spawned_log:
                spawned_log.close()


if __name__ == "__main__":
    sys.exit(main())
