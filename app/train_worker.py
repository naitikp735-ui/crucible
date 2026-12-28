"""Runs one training job (SFT via mlx-lm, ORPO/DPO via the mlx-lm-lora plug-in).

Emits structured @@C@@ JSON events on stdout so the app can record real metrics.
"""
import argparse
import json
import math
import sys
import traceback
from types import SimpleNamespace

PREFIX = "@@C@@ "


def _json_safe(v):
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if hasattr(v, "tolist"):
        try:
            return _json_safe(v.tolist())
        except Exception:
            pass
    if hasattr(v, "item"):
        try:
            return _json_safe(v.item())
        except Exception:
            pass
    return str(v)


def emit(obj):
    sys.stdout.write(PREFIX + json.dumps(_json_safe(obj), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def lr_schedule_config(name, lr, iters, warmup):
    """Build an mlx-lm lr_schedule dict for the requested schedule, or None for constant."""
    name = (name or "constant").lower()
    if name in ("constant", "none", ""):
        return None
    warmup = max(0, int(warmup or 0))
    if name == "cosine":
        cfg = {"name": "cosine_decay", "arguments": [lr, max(1, int(iters)), round(lr * 0.1, 10)]}
    elif name == "linear":
        cfg = {"name": "linear_schedule", "arguments": [lr, round(lr * 0.1, 10), max(1, int(iters))]}
    else:
        raise ValueError(f"unknown lr schedule: {name}")
    if warmup > 0:
        cfg["warmup"] = min(warmup, max(1, int(iters) - 1))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter-path", required=True)
    ap.add_argument("--method", default="sft", choices=["sft", "orpo", "dpo"])
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--steps-per-report", type=int, default=5)
    ap.add_argument("--steps-per-eval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--lr-schedule", default="constant")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--grad-accumulation-steps", type=int, default=1)
    ap.add_argument("--resume-adapter-file", default=None)
    ap.add_argument("--mask-prompt", action="store_true", default=True)
    args = ap.parse_args()

    schedule = lr_schedule_config(args.lr_schedule, args.learning_rate, args.iters, args.warmup)

    class Callback:
        def on_train_loss_report(self, info):
            emit({"type": "train", **info})

        def on_val_loss_report(self, info):
            emit({"type": "val", **info})

    try:
        if args.method in ("orpo", "dpo"):
            run_plugin_training(args, schedule, Callback())
        else:
            run_sft_training(args, schedule, Callback())
        emit({"type": "done"})
    except Exception as e:
        traceback.print_exc()
        emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


def run_sft_training(args, schedule, callback):
    import mlx.core as mx
    import mlx_lm.lora as L
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.datasets import load_dataset

    cfg = dict(L.CONFIG_DEFAULTS)
    cfg.update({
        "model": args.model,
        "data": args.data,
        "adapter_path": args.adapter_path,
        "train": True,
        "fine_tune_type": "lora",
        "optimizer": "adamw",
        "iters": args.iters,
        "learning_rate": args.learning_rate,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "save_every": args.save_every,
        "steps_per_report": args.steps_per_report,
        "steps_per_eval": args.steps_per_eval,
        "val_batches": -1,
        "seed": args.seed,
        "mask_prompt": args.mask_prompt,
        "resume_adapter_file": args.resume_adapter_file,
        "report_to": None,
        "grad_accumulation_steps": max(1, args.grad_accumulation_steps),
        "lora_parameters": {"rank": max(1, args.rank), "dropout": max(0.0, args.dropout), "scale": 20.0},
        "lr_schedule": schedule,
    })
    ns = SimpleNamespace(**cfg)

    orig_print = L.print_trainable_parameters

    def patched(model):
        import io
        import re
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            orig_print(model)
        text = buf.getvalue()
        sys.stdout.write(text)
        m = re.search(r"([\d.]+)%\s*\(([\d.]+)M/([\d.]+)M\)", text)
        if m:
            try:
                trainable = int(sum(v.size for _, v in tree_flatten(model.trainable_parameters())))
                emit({"type": "trainable", "trainable": trainable,
                      "total_m": float(m.group(3)), "pct": float(m.group(1))})
            except Exception as e:
                emit({"type": "warning", "message": f"trainable param count failed: {e}"})

    L.print_trainable_parameters = patched
    emit({"type": "stage", "stage": "loading_model"})
    model, tokenizer = load(ns.model)
    emit({"type": "stage", "stage": "loading_data"})
    train_set, valid_set, test_set = load_dataset(ns, tokenizer)
    emit({"type": "loaded", "train_examples": len(train_set),
          "valid_examples": len(valid_set) if valid_set is not None else 0})
    ns.test = False
    L.train_model(ns, model, train_set, valid_set, training_callback=callback)
    mx.clear_cache()


def run_plugin_training(args, schedule, callback):
    """Run ORPO / DPO through the installed mlx-lm-lora plug-in."""
    try:
        import mlx_lm_lora.train as ML
    except ImportError as e:
        raise RuntimeError("ORPO/DPO needs mlx-lm-lora. Run: pip install -r requirements.txt") from e

    parser = ML.build_parser()
    defaults = vars(parser.parse_args([]))
    defaults.update({
        "model": args.model,
        "data": args.data,
        "adapter_path": args.adapter_path,
        "train": True,
        "test": False,
        "train_mode": args.method,
        "train_type": "lora",
        "iters": args.iters,
        "learning_rate": args.learning_rate,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "save_every": args.save_every,
        "steps_per_report": args.steps_per_report,
        "steps_per_eval": args.steps_per_eval,
        "val_batches": -1,
        "seed": args.seed,
        "gradient_accumulation_steps": max(1, args.grad_accumulation_steps),
        "grad_accumulation_steps": max(1, args.grad_accumulation_steps),
        "lora_parameters": {"rank": max(1, args.rank), "dropout": max(0.0, args.dropout),
                            "scale": 10.0},
        "lr_schedule": schedule,
        "beta": args.beta,
        "mask_prompt": args.mask_prompt,
        "resume_adapter_file": args.resume_adapter_file,
        "fuse": False,
        "wandb": None,
    })
    for k, v in ML.CONFIG_DEFAULTS.items():
        if defaults.get(k) is None:
            defaults[k] = v
    ns = SimpleNamespace(**defaults)
    emit({"type": "stage", "stage": "loading_model"})
    emit({"type": "stage", "stage": "loading_data"})
    ML.run(ns, training_callback=callback)
    import mlx.core as mx
    mx.clear_cache()


if __name__ == "__main__":
    main()
