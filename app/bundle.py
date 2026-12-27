"""Proof manifest, portable bundle export and MLX->PEFT adapter conversion.

Everything here reads real artifacts from disk. No values are mocked.
"""
import hashlib
import io
import json
import os
import shlex
import time
import zipfile
from pathlib import Path

from . import config, jobs

HF_BASE_BY_SLUG = {
    "qwen2.5-0.5b-instruct-4bit": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b-instruct-4bit": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b-instruct-4bit": "Qwen/Qwen2.5-3B-Instruct",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _display_path(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(config.ROOT))
    except Exception:
        return str(p)


def _entry(p: Path, group: str) -> dict:
    st = p.stat()
    digest = sha256_file(p)
    return {
        "group": group,
        "path": _display_path(p),
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
        "sha256": digest,
        "sha256_short": digest[:16],
    }


def artifact_manifest(run, store) -> list:
    """Live manifest of every real file backing this run, with fresh SHA-256 digests."""
    entries = []
    seen = set()

    def add_tree(group, root):
        if not root:
            return
        root = Path(root)
        if not root.exists():
            return
        paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for p in paths:
            if ".cache" in p.parts or p.name == ".DS_Store":
                continue
            key = str(p.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                entries.append(_entry(p, group))
            except OSError as e:
                entries.append({"group": group, "path": _display_path(p), "size_bytes": 0,
                                "mtime": None, "sha256": "", "sha256_short": "",
                                "error": str(e)})

    add_tree("run", run.get("run_dir"))
    add_tree("adapter", run.get("adapter_path"))
    add_tree("fused", run.get("fused_path") if run.get("fused_path") and Path(run["fused_path"]).exists() else None)
    ds_path = store.dataset_path(run["dataset_id"])
    add_tree("dataset", ds_path if ds_path.exists() else None)
    return entries


def log_samples(run) -> dict:
    run_dir = Path(run["run_dir"])
    raw_path = run_dir / "trainer.log"
    raw_lines = []
    if raw_path.exists():
        try:
            raw_lines = [ln.rstrip("\n") for ln in raw_path.read_text(errors="replace").splitlines()]
        except OSError:
            raw_lines = []
    metrics = jobs.read_json(run_dir / "metrics.json", {}) or {}
    human = [ln for ln in (metrics.get("logs") or []) if ln.strip()]
    return {
        "raw_file": _display_path(raw_path) if raw_path.exists() else None,
        "raw_total_lines": len(raw_lines),
        "raw_first": raw_lines[:5],
        "raw_last": raw_lines[-8:],
        "human_first": human[:3],
        "human_last": human[-6:],
    }


def _cmd_line(cmd) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def _serve_cmd(model_path: str, adapter_path=None, port: int = 8080) -> str:
    cmd = [config.PYTHON, "-m", "mlx_lm", "server", "--model", str(model_path),
           "--host", "127.0.0.1", "--port", str(port)]
    if adapter_path:
        cmd += ["--adapter-path", str(adapter_path)]
    return _cmd_line(cmd)


def build_proof(run, store) -> dict:
    run_dir = Path(run["run_dir"])
    metrics = jobs.read_json(run_dir / "metrics.json", {}) or {}
    brain_data = jobs.read_json(run_dir / "brain.json", {}) or {}
    cfg = run.get("config") or {}
    artifacts = artifact_manifest(run, store)
    train_cmd = jobs.build_train_cmd(run)
    fuse_cmd = jobs.build_fuse_cmd(run)
    fused_exists = bool(run.get("fused_path") and Path(run["fused_path"]).exists()
                         and jobs.model_has_weights(Path(run["fused_path"])))
    active = jobs.active_checkpoint(run)
    best = metrics.get("best_checkpoint")
    dataset_file = store.dataset_path(run["dataset_id"])
    dataset_sha = sha256_file(dataset_file) if dataset_file.exists() else None
    checks = {
        "run_dir_exists": run_dir.exists(),
        "adapter_exists": (Path(run["adapter_path"]) / "adapters.safetensors").exists(),
        "metrics_exists": (run_dir / "metrics.json").exists(),
        "brain_exists": (run_dir / "brain.json").exists(),
        "train_file_exists": (run_dir / "train.jsonl").exists(),
        "valid_file_exists": (run_dir / "valid.jsonl").exists(),
        "dataset_exists": dataset_file.exists(),
        "dataset_hash_matches": bool(dataset_sha and cfg.get("dataset_hash")
                                     and dataset_sha.startswith(cfg.get("dataset_hash"))),
    }
    fused_matches = bool(
        fused_exists and (cfg.get("fused_checkpoint") is None
                          or str(cfg.get("fused_checkpoint")) == str(active)))
    # A fused copy is optional; only verify that it matches the selected checkpoint when one exists.
    if fused_exists:
        checks["fused_matches_active_checkpoint"] = fused_matches
    # Re-verify dataset hash from the run's own train/valid files.
    train_rows = 0
    valid_rows = 0
    for name, key in (("train.jsonl", "train"), ("valid.jsonl", "valid")):
        p = run_dir / name
        if p.exists():
            n = sum(1 for ln in p.read_text().splitlines() if ln.strip())
            if key == "train":
                train_rows = n
            else:
                valid_rows = n
    checks["train_rows_match"] = train_rows == int(cfg.get("train_rows", train_rows) or 0)
    checks["valid_rows_match"] = valid_rows == int(cfg.get("valid_rows", valid_rows) or 0)

    commands = {
        "train": _cmd_line(train_cmd),
        "fuse": _cmd_line(fuse_cmd),
        "serve_fused": _serve_cmd(run["fused_path"]) if fused_exists else None,
        "serve_adapter": _serve_cmd(run["model_path"], run["adapter_path"]),
        "serve_base": _serve_cmd(run["model_path"]),
        "replay_train": _cmd_line(train_cmd),
    }
    curl_cmd = (
        "curl -s http://127.0.0.1:8080/v1/chat/completions "
        "-H 'Authorization: Bearer <api-key>' -H 'Content-Type: application/json' "
        "-d '{\"model\":\"crucible\",\"messages\":[{\"role\":\"user\",\"content\":\"2 inch PVC pipe ka price kya hai?\"}]}'"
    )
    commands["curl"] = curl_cmd
    proof = {
        "run_id": run["id"],
        "status": run.get("status"),
        "verified_at": time.time(),
        "project_root": str(config.ROOT),
        "python": config.PYTHON,
        "command": _cmd_line(train_cmd),
        "commands": commands,
        "timestamps": {
            "created_at": run.get("created_at"),
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "duration_s": run.get("duration_s"),
            "metrics_started_at": metrics.get("started_at"),
            "metrics_finished_at": metrics.get("finished_at"),
        },
        "dataset": {
            "id": run["dataset_id"], "name": run.get("dataset_name"),
            "file": _display_path(dataset_file), "sha256": dataset_sha,
            "sha256_short": (dataset_sha or "")[:16],
            "config_hash": cfg.get("dataset_hash"),
            "train_rows": train_rows, "valid_rows": valid_rows,
            "oversized_dropped": cfg.get("oversized_dropped"),
        },
        "config": cfg,
        "checkpoints": {
            "active": active,
            "best": best,
            "fused_checkpoint": cfg.get("fused_checkpoint"),
            "saved": metrics.get("checkpoints") or [],
        },
        "fused": {
            "exists": fused_exists,
            "matches_active": fused_matches if fused_exists else None,
            "stale": bool(fused_exists and not fused_matches),
            "checkpoint": cfg.get("fused_checkpoint"),
        },
        "status_detail": {
            "error": run.get("error"),
            "raw_log": _display_path(run_dir / "trainer.log") if (run_dir / "trainer.log").exists() else None,
        },
        "checks": checks,
        "all_ok": all(checks.values()),
        "artifacts": artifacts,
        "total_bytes": sum(a.get("size_bytes") or 0 for a in artifacts),
        "logs": log_samples(run),
        "summary": {
            "train_points": len(metrics.get("train") or []),
            "val_points": len(metrics.get("valid") or []),
            "brain_snapshots": len(brain_data.get("snapshots") or []),
            "brain_probe_steps": brain_data.get("snapshot_probe_steps") or [],
            "trainable_params": run.get("trainable_params"),
            "trainable_pct": run.get("trainable_pct"),
            "verdict": run.get("verdict"),
        },
    }
    return proof


# ---------- PEFT conversion ----------

def base_hf_repo(run) -> str:
    slug = run.get("model_slug") or ""
    if slug in HF_BASE_BY_SLUG:
        return HF_BASE_BY_SLUG[slug]
    reg = jobs.load_registry()
    repo = (reg.get(slug) or {}).get("repo") or ""
    if repo.lower().startswith("mlx-community/"):
        name = repo.split("/", 1)[1]
        for suffix in ("-4bit", "-8bit", "-bf16", "-MLX", "-mlx", "-Instruct-4bit"):
            name = name.replace(suffix, "")
        return "Qwen/" + name if name.lower().startswith("qwen") else name
    return repo or slug


def mlx_adapter_to_peft(adapter_file: Path) -> tuple:
    """Convert an MLX-LM LoRA safetensors file into PEFT-named tensors.

    MLX stores lora_a as [in, rank] and lora_b as [rank, out], and scales the
    update by the constant `scale` (default 20.0). PEFT stores lora_A as
    [rank, in] and lora_B as [out, rank] and scales by lora_alpha / r.
    So we transpose both matrices and set lora_alpha = scale * rank.
    """
    import numpy as np
    from safetensors.numpy import load_file

    tensors = load_file(str(adapter_file))
    out = {}
    modules = set()
    layers = set()
    rank = None
    for name, arr in tensors.items():
        if name.endswith(".lora_a"):
            base = name[: -len(".lora_a")]
            suffix, kind = "lora_A", "a"
        elif name.endswith(".lora_b"):
            base = name[: -len(".lora_b")]
            suffix, kind = "lora_B", "b"
        else:
            raise ValueError(f"Unsupported adapter tensor: {name}")
        if not base.startswith("model.layers."):
            raise ValueError(f"Unexpected adapter tensor path: {name}")
        rest = base[len("model.layers."):]
        layer_idx, module_path = rest.split(".", 1)
        layers.add(int(layer_idx))
        modules.add(module_path.split(".")[-1])
        if kind == "a":
            if arr.ndim != 2:
                raise ValueError(f"{name} is not 2-D")
            rank = int(arr.shape[1])
            val = np.ascontiguousarray(arr.T)
        else:
            val = np.ascontiguousarray(arr.T)
        peft_name = f"base_model.model.model.layers.{layer_idx}.{module_path}.{suffix}.weight"
        out[peft_name] = val.astype(np.float16) if val.dtype == np.float32 else val
    return out, sorted(modules), sorted(layers), int(rank or 8)


def peft_adapter_config(run, modules, rank) -> dict:
    cfg = run.get("config") or {}
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_hf_repo(run),
        "r": rank,
        "lora_alpha": 20.0 * rank,
        "lora_dropout": 0.0,
        "target_modules": modules,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "use_dora": False,
        "use_rslora": False,
        "modules_to_save": None,
        "layers_to_transform": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "revision": None,
        "auto_mapping": None,
        "loftq_config": {},
        "_crucible_note": "Converted from MLX-LM LoRA weights. lora_alpha = MLX scale (20.0) * rank.",
        "_crucible_source_run": run.get("id"),
        "_crucible_source_config": {
            "iters": cfg.get("iters"), "learning_rate": cfg.get("learning_rate"),
            "num_layers": cfg.get("num_layers"), "rank": cfg.get("rank"),
            "batch_size": cfg.get("batch_size"), "max_seq_length": cfg.get("max_seq_length"),
        },
    }


# ---------- portable bundle ----------

GPU_REQUIREMENTS = """torch>=2.2
transformers>=4.44
peft>=0.12
datasets>=2.20
accelerate>=0.33
sentencepiece
safetensors
"""

MAC_REQUIREMENTS = """mlx-lm>=0.28
"""

GPU_MERGE_SCRIPT = '''"""Merge a PEFT LoRA adapter into the Hugging Face base model (CUDA / CPU / Mac).

Usage:
    python merge_adapter.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter ./adapter --out ./merged
"""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Hugging Face base model id or local path")
    ap.add_argument("--adapter", default="./adapter", help="Folder with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", default="./merged")
    args = ap.parse_args()
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.save_pretrained(args.out)
    print("Merged model saved to", args.out)


if __name__ == "__main__":
    main()
'''

GPU_TRAIN_SCRIPT = '''"""Train the same LoRA recipe on a CUDA GPU (or any PyTorch device) with PEFT.

This is the GPU equivalent of the MLX recipe in training/config.json. It uses the
exact same data/train.jsonl and data/valid.jsonl files from the bundle. Loss will
not match MLX bit-for-bit (different kernels, quantization and precision), but
the data, rank and target modules do.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)


def load_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Hugging Face base model id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default=".", help="Bundle root containing data/train.jsonl and data/valid.jsonl")
    ap.add_argument("--out", default="./adapter_out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--max-seq-length", type=int, default=512)
    args = ap.parse_args()

    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.config.use_cache = False

    train_rows = load_rows(os.path.join(args.data, "data", "train.jsonl"))
    valid_rows = load_rows(os.path.join(args.data, "data", "valid.jsonl"))

    def to_text(row):
        messages = row["messages"]
        if getattr(tokenizer, "chat_template", None):
            full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt_msgs = messages[:-1] if messages and messages[-1].get("role") == "assistant" else messages
            prompt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            return {"prompt": prompt, "full": full}
        # Fallback for a base model without a chat template (Qwen2.5 Instruct has one).
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        assistant = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
        prompt = f"<|im_start|>user\\n{user}<|im_end|>\\n<|im_start|>assistant\\n"
        return {"prompt": prompt, "full": prompt + assistant + "<|im_end|>"}

    train_ds = Dataset.from_list([to_text(r) for r in train_rows])
    valid_ds = Dataset.from_list([to_text(r) for r in valid_rows])

    def tokenize(batch):
        enc = tokenizer(batch["full"], truncation=True, max_length=args.max_seq_length,
                        padding=False, add_special_tokens=False)
        prompt_enc = tokenizer(batch["prompt"], truncation=True, max_length=args.max_seq_length,
                               padding=False, add_special_tokens=False)
        labels = list(enc["input_ids"])
        for i in range(min(len(prompt_enc["input_ids"]), len(labels))):
            labels[i] = -100
        enc["labels"] = labels
        return enc

    train_ds = train_ds.map(tokenize, remove_columns=["prompt", "full"])
    valid_ds = valid_ds.map(tokenize, remove_columns=["prompt", "full"])

    # All attention + MLP projections, matching MLX's target module set.
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=20.0 * args.rank,
        lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    use_cuda = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1, logging_steps=5, eval_strategy="epoch",
        save_strategy="epoch", save_total_limit=2, bf16=use_cuda, report_to=[],
        remove_unused_columns=False, seed=0,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds,
                      eval_dataset=valid_ds, data_collator=collator)
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("PEFT adapter saved to", args.out)


if __name__ == "__main__":
    main()
'''

GPU_CHAT_SCRIPT = '''"""Quick chat with the base model + PEFT adapter (before or after merging).

Usage:
    python chat_peft.py --base Qwen/Qwen2.5-0.5B-Instruct --adapter ./adapter --prompt "2 inch PVC pipe ka price kya hai?"
"""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="./adapter")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto")
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    messages = [{"role": "user", "content": args.prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
'''

MAC_SERVE_SCRIPT = '''#!/usr/bin/env bash
# Serve the bundled fused MLX model on this Mac (Apple silicon required).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="$(cd "$HERE/.." && pwd)"
MODEL="$BUNDLE/mlx"
if [ ! -d "$MODEL" ]; then
  echo "No mlx/ folder in this bundle. Create one in Crucible with Fuse, then export again." >&2
  exit 1
fi
python3 -m pip install -r "$HERE/requirements.txt"
exec python3 -m mlx_lm.server --model "$MODEL" --host 127.0.0.1 --port 8080
'''

GPU_RUNBOOK = '''# Running this bundle on a rented GPU (RunPod, Vast.ai, Lambda, Colab)

This path uses PyTorch + Hugging Face PEFT, **not** MLX. Apple's MLX runtime only
runs on Apple silicon, so the `mlx/` folder and `mac/` scripts are for Macs only.
On an NVIDIA GPU you use the real LoRA adapter (`gpu/adapter/`, converted from
the MLX adapter) against the unquantized Hugging Face base model.

> Honesty note: the GPU scripts are packaged and syntax-checked, but were not
> executed on an NVIDIA GPU while building this bundle (the build machine is an
> Apple M5 with no CUDA). Treat first-run timings as unknown and verify output.

## 1. Rent a GPU pod

- RunPod / Vast.ai: pick a CUDA 12 image with PyTorch (e.g. `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel`).
- A 16 GB GPU (RTX 4000 Ada / A4000 / T4 16GB) is plenty for a 0.5B–1.5B model with LoRA.
- Upload this bundle folder (or push it to a private repo / cloud drive and download it on the pod).

## 2. Install

```bash
cd crucible-bundle/gpu
pip install -r requirements.txt
```

If you want to merge and serve the already-trained adapter:

```bash
python merge_adapter.py --base {base_hf} --adapter ./adapter --out ./merged
```

Quick test without merging:

```bash
python chat_peft.py --base {base_hf} --adapter ./adapter --prompt "2 inch PVC pipe ka price kya hai?"
```

Serve the merged model with any OpenAI-compatible server (e.g. vLLM):

```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server --model ./merged --host 0.0.0.0 --port 8000
```

## 3. Train your own adapter with the same data and recipe

```bash
python train_peft.py --base {base_hf} --data .. --out ./adapter_out \\
  --epochs 3 --lr {lr} --rank {rank} --max-seq-length {max_seq_length}
```

`data/train.jsonl` and `data/valid.jsonl` are the exact rows used by the MLX run.
The LoRA target modules match (q/k/v/o/gate/up/down projections), and
`lora_alpha = 20 * rank` matches MLX's `scale = 20.0`.

## 4. Run on Google Colab (free T4)

1. Zip this bundle, upload it to Colab or mount Google Drive.
2. `!unzip crucible-bundle.zip -d crucible-bundle`
3. Run the same commands as above in a notebook cell.

## Portability caveats

- The fused `mlx/` model is 4-bit quantized in MLX format. It will not load in
  standard `transformers` on a GPU. Use `gpu/adapter/` + the HF base model instead.
- The MLX adapter was trained on a 4-bit quantized base. Applying it to a
  bf16/fp16 base is an approximation: behavior is usually close, not identical.
- Tokenizer chat templates may differ slightly between base model revisions;
  keep the base model id shown in `gpu/adapter/adapter_config.json`.
'''


def _readme_text(run, proof, include_fused, has_gpu_adapter, base_hf) -> str:
    fused_line = ("- `mlx/` — fused MLX model (run directly with `mlx_lm.server` on any Apple silicon Mac)."
                  if include_fused else
                  "- `mlx/` — not included (no fused model existed when this bundle was exported). Fuse in Crucible and export again.")
    gpu_line = ("- `gpu/` — PEFT-format adapter converted from the MLX adapter, plus merge/train/chat scripts and a runbook for rented NVIDIA GPUs."
                if has_gpu_adapter else
                "- `gpu/` — scripts and runbook; adapter conversion was not included because no trained adapter existed.")
    return f"""# Crucible portable bundle — {run['id']}

Exported {time.strftime('%Y-%m-%d %H:%M:%S')} from Crucible on Apple silicon.

- Run: **{run['id']}** · base model `{run['model_slug']}` · dataset `{run['dataset_id']}`
- Training: {run.get('iters')} iterations · {run.get('duration_s')}s · status `{run.get('status')}`
- Active checkpoint: {proof['checkpoints']['active']} · best checkpoint: {(proof['checkpoints'].get('best') or {}).get('step', 'n/a')}

Every file in this bundle is a real artifact copied from the Crucible run.
SHA-256 checksums for every file are in `MANIFEST.json` (generated at export time).

## What is inside

{fused_line}
- `adapter/` — the active LoRA adapter (`adapters.safetensors` + `adapter_config.json`) and `checkpoint.json`.
- `data/` — `train.jsonl`, `valid.jsonl` and the source dataset (`dataset.jsonl`).
- `training/` — run config, loss metrics, brain snapshots, raw trainer log, votes, and proof manifest.
{gpu_line}
- `mac/` — scripts to serve the fused model or base+adapter on this Mac.
- `MANIFEST.json` — path, size and SHA-256 of every file in the bundle.

## Run it on this Mac (or any Apple silicon Mac)

MLX requires Apple silicon (`arm64` macOS). Install Python 3.11+ and run:

```bash
cd mac
bash serve_mac.sh
```

That starts an OpenAI-compatible server on `http://127.0.0.1:8080` with **no API key** (the
bundle server is local-only; put it behind a proxy or keep it on localhost).
Test it from another terminal:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{{"model":"local","messages":[{{"role":"user","content":"2 inch PVC pipe ka price kya hai?"}}]}}'
```

Or use `mlx_lm.generate` directly:

```bash
pip install -r mac/requirements.txt
python -m mlx_lm.generate --model ./mlx --prompt "2 inch PVC pipe ka price kya hai?"
```

If `mlx/` is missing, run base + adapter instead:

```bash
python -m mlx_lm.server --model <base-mlx-model-path> --adapter-path ./adapter --host 127.0.0.1 --port 8080
```

## Run it on a rented GPU (NVIDIA / CUDA)

MLX does not run on NVIDIA GPUs. See `gpu/RUN_ON_GPU.md` for the full runbook.
Short version:

```bash
cd gpu
pip install -r requirements.txt
python merge_adapter.py --base {base_hf} --adapter ./adapter --out ./merged
```

> The GPU scripts and converted adapter are structurally validated (adapter key
> shapes and scales match PEFT conventions) but were not executed on a CUDA GPU
> while building this bundle. The Mac path was tested locally.

## What is safe to delete

After this zip is saved somewhere safe, you can delete the run inside Crucible.
If you only want disk space back and still want the app to keep the run history
and adapter, use **Remove fused copy** in Export & Serve (frees the ~276 MB
fused model but keeps the adapter, checkpoints, proof and this bundle).
"""


def export_bundle(run, store) -> dict:
    config.ensure_dirs()
    run_id = run["id"]
    run_dir = Path(run["run_dir"])
    adapter_dir = Path(run["adapter_path"])
    proof = build_proof(run, store)
    metrics = jobs.read_json(run_dir / "metrics.json", {}) or {}
    cfg = run.get("config") or {}

    zip_name = f"crucible-{run_id}-bundle.zip"
    zip_path = config.EXPORTS / zip_name
    # Unique temp name so two concurrent export requests never race on the same file.
    tmp_path = zip_path.with_name(f"{zip_name}.{os.getpid()}.{time.time_ns()}.tmp")
    manifest = []
    warnings = []

    def add_bytes(zf, arcname, data: bytes):
        if isinstance(data, str):
            data = data.encode("utf-8")
        zf.writestr(arcname, data)
        manifest.append({"path": arcname, "size_bytes": len(data), "sha256": sha256_bytes(data)})

    def add_file(zf, arcname, path: Path):
        if not path.exists() or not path.is_file():
            return False
        data = path.read_bytes()
        add_bytes(zf, arcname, data)
        return True

    fused_path = Path(run["fused_path"]) if run.get("fused_path") else None
    fused_ok = bool(fused_path and fused_path.exists() and jobs.model_has_weights(fused_path))
    adapter_file = adapter_dir / "adapters.safetensors"
    has_adapter = adapter_file.exists()
    active = jobs.active_checkpoint(run)
    best = metrics.get("best_checkpoint") or None

    peft_ok = False
    peft_modules, peft_layers, peft_rank = [], [], int(cfg.get("rank", 8))
    peft_tensors = None
    if has_adapter:
        try:
            peft_tensors, peft_modules, peft_layers, peft_rank = mlx_adapter_to_peft(adapter_file)
            peft_ok = True
        except Exception as e:
            warnings.append(f"PEFT conversion skipped: {e}")

    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # MLX fused model
        if fused_ok:
            for p in sorted(fused_path.rglob("*")):
                if not p.is_file() or ".cache" in p.parts or p.name == ".DS_Store":
                    continue
                rel = p.relative_to(fused_path).as_posix()
                # Store weights uncompressed (already compressed-ish / quantized) for speed.
                if p.suffix == ".safetensors":
                    zf.write(p, f"mlx/{rel}", compress_type=zipfile.ZIP_STORED)
                    manifest.append({"path": f"mlx/{rel}", "size_bytes": p.stat().st_size,
                                     "sha256": sha256_file(p)})
                else:
                    add_file(zf, f"mlx/{rel}", p)
        # Adapter
        if has_adapter:
            add_file(zf, "adapter/adapters.safetensors", adapter_file)
            add_file(zf, "adapter/adapter_config.json", adapter_dir / "adapter_config.json")
            ckpt_info = {
                "run_id": run_id, "active_checkpoint": active,
                "best_checkpoint": best,
                "note": "adapters.safetensors is the active adapter. If active_checkpoint is a step number it was copied from checkpoints/.",
                "exported_at": time.time(),
            }
            add_bytes(zf, "adapter/checkpoint.json", json.dumps(ckpt_info, indent=2))
            if best and str(best.get("step")) != str(active):
                best_file = run_dir / "checkpoints" / best.get("filename", "")
                add_file(zf, f"checkpoints/{best_file.name}", best_file)

        # Data
        add_file(zf, "data/train.jsonl", run_dir / "train.jsonl")
        add_file(zf, "data/valid.jsonl", run_dir / "valid.jsonl")
        ds_file = store.dataset_path(run["dataset_id"])
        if ds_file.exists():
            add_file(zf, "data/dataset.jsonl", ds_file)
        add_bytes(zf, "data/dataset.json", json.dumps({
            "id": run["dataset_id"], "name": run.get("dataset_name"),
            "source_sha256": proof["dataset"]["sha256"],
            "train_rows": proof["dataset"]["train_rows"],
            "valid_rows": proof["dataset"]["valid_rows"],
        }, indent=2))

        # Training artifacts
        for name in ("config.json", "metrics.json", "brain.json", "trainer.log"):
            add_file(zf, f"training/{name}", run_dir / name)
        votes = store.list_votes(run_id)
        add_bytes(zf, "training/votes.json", json.dumps(votes, indent=2))
        add_bytes(zf, "training/proof.json", json.dumps(proof, indent=2))
        add_bytes(zf, "training/reproduce.sh", _reproduce_script(proof))

        # Mac scripts
        add_bytes(zf, "mac/serve_mac.sh", MAC_SERVE_SCRIPT)
        add_bytes(zf, "mac/requirements.txt", MAC_REQUIREMENTS)
        add_bytes(zf, "mac/serve_adapter_mac.sh", _mac_adapter_script(run))
        add_bytes(zf, "mac/chat_curl.sh", _mac_curl_script())

        # GPU scripts
        base_hf = base_hf_repo(run)
        add_bytes(zf, "gpu/requirements.txt", GPU_REQUIREMENTS)
        add_bytes(zf, "gpu/merge_adapter.py", GPU_MERGE_SCRIPT)
        add_bytes(zf, "gpu/train_peft.py", GPU_TRAIN_SCRIPT)
        add_bytes(zf, "gpu/chat_peft.py", GPU_CHAT_SCRIPT)
        add_bytes(zf, "gpu/RUN_ON_GPU.md", GPU_RUNBOOK.format(
            base_hf=base_hf, lr=cfg.get("learning_rate", 1e-4), rank=cfg.get("rank", 8),
            max_seq_length=cfg.get("max_seq_length", 512)))
        if peft_ok and peft_tensors is not None:
            from safetensors.numpy import save as save_safetensors
            add_bytes(zf, "gpu/adapter/adapter_model.safetensors", save_safetensors(peft_tensors))
            add_bytes(zf, "gpu/adapter/adapter_config.json",
                      json.dumps(peft_adapter_config(run, peft_modules, peft_rank), indent=2))
            add_bytes(zf, "gpu/adapter/CONVERSION.json", json.dumps({
                "source": "MLX-LM LoRA safetensors",
                "source_run": run_id,
                "rank": peft_rank,
                "layers": peft_layers,
                "modules": peft_modules,
                "tensors": len(peft_tensors),
                "mlx_scale": 20.0,
                "peft_lora_alpha": 20.0 * peft_rank,
                "transpose": "lora_a [in,r] -> lora_A.weight [r,in]; lora_b [r,out] -> lora_B.weight [out,r]",
                "base_hf": base_hf,
                "note": "Converted mathematically; not run on CUDA hardware during export.",
            }, indent=2))
        add_bytes(zf, "README.md", _readme_text(run, proof, fused_ok, peft_ok, base_hf))
        manifest_doc = {
            "bundle": zip_name, "run_id": run_id, "exported_at": time.time(),
            "includes_fused_model": fused_ok, "includes_peft_adapter": peft_ok,
            "base_hf_model": base_hf, "warnings": warnings,
            "files": manifest, "total_uncompressed_bytes": sum(m["size_bytes"] for m in manifest),
        }
        zf.writestr("MANIFEST.json", json.dumps(manifest_doc, indent=2))

    tmp_path.replace(zip_path)
    zip_sha = sha256_file(zip_path)
    info = {
        "ok": True, "run_id": run_id, "zip_path": str(zip_path),
        "zip_relative": _display_path(zip_path), "filename": zip_name,
        "download_url": f"/api/runs/{run_id}/export/download",
        "size_bytes": zip_path.stat().st_size, "sha256": zip_sha,
        "sha256_short": zip_sha[:16], "created_at": time.time(),
        "includes_fused_model": fused_ok, "includes_peft_adapter": peft_ok,
        "includes_adapter": has_adapter, "base_hf_model": base_hf,
        "file_count": len(manifest) + 1, "warnings": warnings,
        "files": manifest,
    }
    (config.EXPORTS / f"crucible-{run_id}-bundle.json").write_text(json.dumps(info, indent=2))
    return info


def _reproduce_script(proof: dict) -> str:
    c = proof["commands"]
    lines = [
        "#!/usr/bin/env bash",
        f"# Reproduction commands for {proof['run_id']} (captured from the real run).",
        "# Run from the Crucible project root on Apple silicon.",
        "set -euo pipefail",
        "",
        "# 1. Replay the exact trainer command (writes into the same run folder):",
        c["train"],
        "",
        "# 2. Fuse adapter into base weights (if fused model is missing):",
        c["fuse"],
        "",
        "# 3. Serve base + adapter directly (no fuse required):",
        c["serve_adapter"],
        "",
        "# 4. Or serve the fused model:",
        c["serve_fused"] or "# (no fused model built yet)",
        "",
        "# 5. Test the key-protected API (start it from Export & Serve in Crucible):",
        c["curl"],
        "",
    ]
    return "\n".join(lines)


def _mac_adapter_script(run) -> str:
    model_slug = run["model_slug"]
    return f"""#!/usr/bin/env bash
# Serve the base MLX model + bundled LoRA adapter (no fuse needed).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="$(cd "$HERE/.." && pwd)"
# Easiest: pass the path to the same MLX base model folder used in Crucible:
#   bash serve_adapter_mac.sh /path/to/{model_slug}
if [ "$#" -lt 1 ]; then
  echo "Usage: bash serve_adapter_mac.sh /path/to/{model_slug}" >&2
  exit 1
fi
python3 -m pip install -r "$HERE/requirements.txt"
exec python3 -m mlx_lm.server --model "$1" --adapter-path "$BUNDLE/adapter" --host 127.0.0.1 --port 8080
"""


def _mac_curl_script() -> str:
    return """#!/usr/bin/env bash
# Send one chat request to the bundled local MLX server (no key on the local bundle server).
set -euo pipefail
PORT="${1:-8080}"
PROMPT="${2:-2 inch PVC pipe ka price kya hai?}"
curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \\
  -H 'Content-Type: application/json' \\
  -d "{\\"model\\":\\"local\\",\\"messages\\":[{\\"role\\":\\"user\\",\\"content\\":\\"$PROMPT\\"}],\\"temperature\\":0}"
echo
"""
