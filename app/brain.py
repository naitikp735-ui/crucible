"""Real adapter-delta math for the live brain projection, plus run verdicts."""
import json
import re
from pathlib import Path

import numpy as np

MODULE_MAP = {
    "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
    "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
}
_MOD_RE = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.(lora_[ab])\b")
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def parse_adapter_key(key):
    """Map a safetensors key to (layer_index, short_module_name), or None."""
    lm = _LAYER_RE.search(key)
    mm = _MOD_RE.search(key)
    if not lm or not mm:
        return None
    return int(lm.group(1)), MODULE_MAP[mm.group(1)]


def module_deltas(arrays, scale=1.0):
    """Frobenius norm of each LoRA delta W = scale * (B @ A) per (layer, module).

    arrays maps safetensors keys to array-like values. mlx_lm stores A as
    (in, rank) and B as (rank, out), so the weight delta is scale * B^T @ A^T
    (same Frobenius norm as scale * A @ B).
    """
    grouped = {}
    for key, val in arrays.items():
        parsed = parse_adapter_key(key)
        if not parsed:
            continue
        layer, module = parsed
        kind = key.rsplit(".", 1)[-1]
        arr = np.array(val, dtype=np.float32) if not isinstance(val, np.ndarray) else val.astype(np.float32)
        grouped.setdefault((layer, module), {})[kind] = arr
    out = []
    for (layer, module), mats in sorted(grouped.items()):
        a, b = mats.get("lora_a"), mats.get("lora_b")
        if a is None or b is None:
            continue
        # lora_a is (in, rank), lora_b is (rank, out); ||A B|| == ||B^T A^T||
        delta = (a @ b) * float(scale)
        out.append({"layer": layer, "module": module, "norm": float(np.linalg.norm(delta))})
    return out


def normalize_deltas(deltas):
    if not deltas:
        return []
    max_norm = max(d["norm"] for d in deltas)
    return [{**d, "n": (d["norm"] / max_norm if max_norm > 0 else 0.0)} for d in deltas]


def load_adapter_arrays(adapter_path):
    """Read adapters.safetensors with MLX (imported lazily) -> dict of numpy arrays."""
    import mlx.core as mx
    loaded = mx.load(str(adapter_path))
    return {k: np.array(v) for k, v in loaded.items()}


def adapter_scale(adapter_dir):
    cfg = Path(adapter_dir) / "adapter_config.json"
    try:
        data = json.loads(cfg.read_text())
        lp = data.get("lora_parameters") or {}
        rank = float(lp.get("rank", 8))
        scale = float(lp.get("scale", 20.0))
        return scale / rank if rank else 1.0
    except Exception:
        return 1.0


def adapter_deltas(adapter_path):
    adapter_path = Path(adapter_path)
    arrays = load_adapter_arrays(adapter_path)
    return module_deltas(arrays, scale=adapter_scale(adapter_path.parent))


# ---------- verdicts ----------

def _points(points):
    out = []
    for p in points or []:
        if isinstance(p, dict):
            out.append((float(p.get("iter", len(out) + 1)), float(p.get("loss"))))
        else:
            out.append((float(p[0]), float(p[1])))
    return out


def train_verdict(train_points, val_points):
    train = _points(train_points)
    val = _points(val_points)
    if not train:
        return {"code": "unknown", "label": "no metrics recorded",
                "initial_train_loss": None, "final_train_loss": None,
                "improvement_pct": None}
    initial = train[0][1]
    final = train[-1][1]
    improvement = (initial - final) / initial if initial else 0.0
    result = {
        "code": "improved",
        "initial_train_loss": initial,
        "final_train_loss": final,
        "improvement_pct": round(improvement * 100, 2),
        "initial_val_loss": val[0][1] if val else None,
        "final_val_loss": val[-1][1] if val else None,
    }
    vals = [v for _, v in val]
    overfitting = (
        len(vals) >= 4
        and vals[-1] > vals[-2]
        and vals[-1] > min(vals) * 1.05
    )
    if final >= initial:
        result.update(code="worse", label="no improvement — final loss ≥ initial loss")
    elif overfitting:
        result.update(code="overfitting", label="overfitting — valid loss rising")
    elif improvement < 0.02:
        result.update(code="converged", label="converged — loss barely moved")
    else:
        result.update(code="improved", label="still improving")
    return result
