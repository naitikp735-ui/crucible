#!/usr/bin/env python3
"""End-to-end acceptance smoke test for Crucible.

Runs the full local flow against a live Crucible server on 127.0.0.1:7860
(starting one itself if none is reachable):
  default 0.5B model -> sample dataset upload -> 40-iteration LoRA training
  -> real loss + brain snapshots verified -> base vs adapter evaluation
  -> fuse -> key-protected local API -> curl reply -> stop API.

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
SAMPLE_DATASET = ROOT / "examples" / "sample-hardware-shop.jsonl"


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
    content = SAMPLE_DATASET.read_text(encoding="utf-8")
    ds = client.post("/api/datasets", {
        "name": "Smoke Hardware Shop",
        "filename": SAMPLE_DATASET.name,
        "content": content,
    })
    report = ds.get("report") or {}
    say(ds.get("rows", 0) == 42 and ds.get("valid_rows", 0) >= 1, "sample dataset uploaded & validated",
        f"{ds['id']} · {ds['rows']} rows → {ds['train_rows']} train / {ds['valid_rows']} held-out")
    info(f"validation report: total={report.get('total', '?')} valid={report.get('valid', '?')} "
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
    prompts = [v["prompt"] for v in valid[:2]]
    res = client.post("/api/evaluate", {"run_id": run["id"], "prompts": prompts, "max_tokens": 80, "temperature": 0.0})
    rows = res.get("results") or []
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


def main():
    ap = argparse.ArgumentParser(description="Crucible end-to-end smoke test")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CRUCIBLE_PORT", DEFAULT_PORT)))
    ap.add_argument("--url", default=None, help="use an already running server at this URL")
    ap.add_argument("--no-spawn", action="store_true", help="never start a server; require one to be running")
    args = ap.parse_args()

    base = (args.url or f"http://127.0.0.1:{args.port}").rstrip("/")
    client = Client(base)
    spawned_proc, spawned_log, log_path = None, None, None
    started = time.time()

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

        cfg = {"model": slug, "dataset_id": ds["id"], "iters": 40, "learning_rate": 1e-4,
               "num_layers": 8, "batch_size": 1, "max_seq_length": 512}
        plan = client.post("/api/train/preflight", cfg)
        say(bool(plan.get("can_start")), "preflight plan ready",
            f"{plan['config']['iters']} iters · save every {plan['config']['save_every']} · "
            f"{plan['stats']['train_rows']} train / {plan['stats']['valid_rows']} valid rows · "
            f"{plan['ram']['estimated_gb']} GB est. RAM · {plan['trainable']['pct']}% trainable")
        started_run = client.post("/api/train/start", cfg)
        run_id = started_run["run"]["id"]
        say(True, "training started", f"{run_id} · 40 iters")
        run = poll_run(client, run_id)
        say(run.get("status") == "done", "training finished", f"{run.get('duration_s')}s · status {run.get('status')}")
        check_loss(run)
        check_brain(client, run)
        check_eval(client, run)
        check_fuse(client, run)
        check_serve(client, run)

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
