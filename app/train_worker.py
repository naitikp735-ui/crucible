"""Runs one MLX-LM LoRA training job, emitting structured @@C@@ JSON events on stdout."""
import argparse
import json
import sys
import traceback
from types import SimpleNamespace

PREFIX = "@@C@@ "


def emit(obj):
    sys.stdout.write(PREFIX + json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter-path", required=True)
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
    ap.add_argument("--grad-accumulation-steps", type=int, default=1)
    ap.add_argument("--resume-adapter-file", default=None)
    ap.add_argument("--mask-prompt", action="store_true", default=True)
    args = ap.parse_args()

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
        "lora_parameters": {"rank": max(1, args.rank), "dropout": 0.0, "scale": 20.0},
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

    class Callback:
        def on_train_loss_report(self, info):
            emit({"type": "train", **info})

        def on_val_loss_report(self, info):
            emit({"type": "val", **info})

    try:
        ns.lr_schedule = None
        ns.test = False
        emit({"type": "stage", "stage": "loading_model"})
        model, tokenizer = load(ns.model)
        emit({"type": "stage", "stage": "loading_data"})
        train_set, valid_set, test_set = load_dataset(ns, tokenizer)
        emit({"type": "loaded", "train_examples": len(train_set),
              "valid_examples": len(valid_set) if valid_set is not None else 0})
        ns.lr_schedule = None
        L.train_model(ns, model, train_set, valid_set, training_callback=Callback())
        mx.clear_cache()
        emit({"type": "done"})
    except Exception as e:
        traceback.print_exc()
        emit({"type": "error", "error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


if __name__ == "__main__":
    main()
