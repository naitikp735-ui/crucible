import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Data and models live in ~/.crucible by default; set CRUCIBLE_DATA to move them.
DATA = Path(os.environ.get("CRUCIBLE_DATA") or (Path.home() / ".crucible")).expanduser()
LEGACY_DATA = ROOT / "data"
MODELS = DATA / "models"
FUSED = MODELS / "fused"
DATASETS = DATA / "datasets"
RUNS = DATA / "runs"
ADAPTERS = DATA / "adapters"
EXPORTS = DATA / "exports"
STATIC = ROOT / "static"
DB_PATH = DATA / "app.db"

PYTHON = sys.executable
APP_PORT = int(os.environ.get("CRUCIBLE_PORT", "7860"))
HOST = "127.0.0.1"

# Curated catalog: Qwen 2.5 Instruct 0.5B–7B in 4-bit MLX format (Apache 2.0).
CATALOG = [
    {
        "repo": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "slug": "qwen2.5-0.5b-instruct-4bit",
        "label": "Qwen2.5 0.5B Instruct",
        "params": "0.49B",
        "quant": "4-bit",
        "size_gb": 0.28,
        "layers": 24,
        "license": "Apache 2.0",
        "default": True,
        "note": "Fast smoke model · runs on any Apple Silicon Mac",
    },
    {
        "repo": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "slug": "qwen2.5-1.5b-instruct-4bit",
        "label": "Qwen2.5 1.5B Instruct",
        "params": "1.54B",
        "quant": "4-bit",
        "size_gb": 0.92,
        "layers": 28,
        "license": "Apache 2.0",
        "default": False,
        "note": "Balanced default for 8 GB+ Macs",
    },
    {
        "repo": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "slug": "qwen2.5-3b-instruct-4bit",
        "label": "Qwen2.5 3B Instruct",
        "params": "3.09B",
        "quant": "4-bit",
        "size_gb": 1.80,
        "layers": 36,
        "license": "Apache 2.0",
        "default": False,
        "note": "Good quality on 16 GB+ Macs",
    },
    {
        "repo": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "slug": "qwen2.5-7b-instruct-4bit",
        "label": "Qwen2.5 7B Instruct",
        "params": "7.61B",
        "quant": "4-bit",
        "size_gb": 4.30,
        "layers": 28,
        "license": "Apache 2.0",
        "default": False,
        "note": "Needs 16 GB+ Mac for training",
    },
]

MODULES = ["q", "k", "v", "o", "gate", "up", "down"]
LEGACY_SAMPLE_DATASET_ID = "sample-hardware-shop"

# Plain-language help for every setting (what it does, safe value, when to change).
SETTING_HELP = {
    "method": {
        "what": "How the adapter learns. LoRA (SFT) learns from example answers; ORPO and DPO learn from chosen vs rejected answer pairs.",
        "safe": "LoRA (SFT) for normal chat datasets.",
        "when": "Pick ORPO or DPO when your dataset has prompt, chosen and rejected columns (for example edited feedback).",
    },
    "model": {
        "what": "The base model that gets fine-tuned. Small 4-bit Qwen models train fastest on a Mac.",
        "safe": "Qwen2.5 0.5B–1.5B on 8–16 GB Macs.",
        "when": "Use a larger model only when answers need more general knowledge and memory is free.",
    },
    "dataset": {
        "what": "The training conversations. Rows are validated, deduplicated and split 90/10 into train and validation.",
        "safe": "50–1000 varied rows.",
        "when": "Change when you have new or corrected examples (or use Data Maker to create more).",
    },
    "epochs": {
        "what": "How many times the model sees the training data. We convert epochs to iterations for you.",
        "safe": "2–4 epochs for small datasets.",
        "when": "Increase if validation loss is still falling; lower if it starts rising.",
    },
    "iters": {
        "what": "Number of optimizer steps. One iteration is one batch of examples.",
        "safe": "60–300 for a first run.",
        "when": "Use more when the dataset is large, or refine from a finished run.",
    },
    "learning_rate": {
        "what": "How large each update to the adapter is.",
        "safe": "1e-4 for LoRA.",
        "when": "Lower to 5e-5 if loss jumps or validation gets worse; raise to 2e-4 only if loss barely moves.",
    },
    "rank": {
        "what": "LoRA rank: how much extra capacity the adapter can store. Higher = bigger adapter and slower steps.",
        "safe": "8 for small datasets; 16 for more complex style.",
        "when": "Raise to 16–32 only if the model underfits (training and validation loss both stay high).",
    },
    "dropout": {
        "what": "Randomly drops part of the adapter during training to reduce overfitting.",
        "safe": "0.0–0.05.",
        "when": "Raise to 0.05–0.1 when validation loss rises while training loss keeps falling.",
    },
    "lr_schedule": {
        "what": "How the learning rate changes over the run: constant, cosine decay, linear decay, or a warmup before decay.",
        "safe": "constant for short runs; cosine for longer runs.",
        "when": "Use cosine or linear decay for runs longer than a few hundred steps, or when loss gets noisy near the end.",
    },
    "warmup": {
        "what": "Steps at the start where the learning rate rises slowly from near zero. Only active with a decay schedule.",
        "safe": "0 for short runs; 5–10% of iterations for long runs.",
        "when": "Add when the first few iterations show unstable or spiky loss.",
    },
    "grad_accumulation_steps": {
        "what": "Accumulates gradients over several batches before updating weights. Larger effective batch without more memory.",
        "safe": "1; 4 if loss is noisy.",
        "when": "Increase when training is noisy or the dataset is small.",
    },
    "batch_size": {
        "what": "Examples processed together per step. Larger batches use more memory.",
        "safe": "1 on 8–16 GB Macs.",
        "when": "Raise to 2–4 only if memory has plenty of room and steps are slow.",
    },
    "max_seq_length": {
        "what": "Maximum tokens per example. Longer rows above this are dropped or truncated by the trainer.",
        "safe": "512 for short chats; 1024 for long documents.",
        "when": "Increase when rows are being dropped as too long; lower to save memory.",
    },
    "num_layers": {
        "what": "How many of the model's last layers get LoRA adapters.",
        "safe": "8 (or all layers for small 0.5B models).",
        "when": "Raise when the model needs deeper behavior changes; lower to train faster.",
    },
    "save_every": {
        "what": "Save a checkpoint and run validation after this many iterations. Checkpoints let you switch to the best step.",
        "safe": "10–20 for short runs; leave on automatic.",
        "when": "Lower to inspect progress more often; raise to speed up very long runs.",
    },
    "seed": {
        "what": "Random seed for data splitting and training. Same seed + same settings gives a repeatable run.",
        "safe": "0.",
        "when": "Change only if you want a different random sample/order for comparison.",
    },
    "data_maker_count": {
        "what": "How many new conversations the cloud model should write. There is no upper cap.",
        "safe": "Any positive whole number; start small and ask for more if needed.",
        "when": "Ask for more when you have more documents to cover; more conversations use more storage and API tokens.",
    },
}


def ensure_dirs():
    for d in (DATA, MODELS, FUSED, DATASETS, RUNS, ADAPTERS, EXPORTS):
        d.mkdir(parents=True, exist_ok=True)


def _move_file(src: Path, dst: Path, moved: list, base: Path):
    """Move one file, merging into existing destination folders without overwriting newer data."""
    rel = str(src.relative_to(base))
    if dst.exists():
        try:
            if dst.is_file() and dst.stat().st_size == 0 and src.stat().st_size > 0:
                dst.unlink()
            else:
                return False
        except OSError:
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(src), str(dst))
    except Exception:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    moved.append(rel)
    return True


def _merge_move(src: Path, dst: Path, moved: list, base: Path):
    """Recursively merge a legacy directory into DATA, leaving non-empty conflicts in place."""
    if not src.exists():
        return
    if src.is_file():
        _move_file(src, dst, moved, base)
        return
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(src), str(dst))
            moved.append(str(src.relative_to(base)))
        except Exception:
            shutil.copytree(src, dst)
            moved.append(str(src.relative_to(base)))
        return
    for child in list(src.iterdir()):
        if child.name.startswith("."):
            continue
        _merge_move(child, dst / child.name, moved, base)
    try:
        if src.exists() and not any(src.iterdir()):
            src.rmdir()
    except OSError:
        pass


def _patch_db_paths(db_path: Path, old: Path, new: Path):
    """Point run rows in an already-existing database at the moved data folder."""
    import sqlite3
    if not db_path.exists() or db_path.stat().st_size == 0:
        return
    try:
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "runs" not in tables:
                return
            old_s, new_s = str(old), str(new)
            for col in ("run_dir", "adapter_path", "fused_path", "model_path"):
                conn.execute(
                    f"UPDATE runs SET {col}=? || substr({col}, ?) WHERE {col} LIKE ?",
                    (new_s, len(old_s) + 1, old_s + "/%"))
            conn.execute("UPDATE runs SET model_path=replace(model_path, ?, ?) WHERE model_path LIKE ?",
                         (old_s + "/", new_s + "/", old_s + "/%"))
            conn.commit()
        finally:
            conn.close()
    except sqlite3.Error:
        pass


def migrate_legacy_data():
    """Move an older repo-local data/ folder into ~/.crucible once, safely.

    Runs when CRUCIBLE_DATA is unset and a repo-local data/ folder still has
    entries, even if ~/.crucible already exists: files are merged entry by
    entry, non-empty conflicts are left in place, and run paths in an existing
    database are rewritten to the new location. Nothing is deleted on failure.
    """
    if os.environ.get("CRUCIBLE_DATA") or DATA == LEGACY_DATA:
        return {"migrated": False, "reason": "custom data path"}
    if not LEGACY_DATA.exists():
        return {"migrated": False, "reason": "nothing to migrate"}
    ensure_dirs()
    moved = []
    legacy_db = LEGACY_DATA / "app.db"
    new_db = DATA / "app.db"
    db_moved = False
    try:
        # If the legacy database has data and the new one is missing/empty, take it first.
        if legacy_db.exists() and legacy_db.stat().st_size > 0:
            if not new_db.exists() or new_db.stat().st_size == 0:
                if new_db.exists():
                    new_db.unlink()
                shutil.move(str(legacy_db), str(new_db))
                moved.append("app.db")
                db_moved = True
            else:
                # Both exist: keep the existing DB, remove only an empty legacy stub later.
                pass
        entries = [p for p in LEGACY_DATA.iterdir()
                   if not p.name.startswith(".") and p.name != "app.db"]
        for src in entries:
            _merge_move(src, DATA / src.name, moved, LEGACY_DATA)
        if legacy_db.exists() and legacy_db.stat().st_size == 0:
            try:
                legacy_db.unlink()
            except OSError:
                pass
    except Exception as e:
        return {"migrated": False, "error": f"{type(e).__name__}: {e}"}
    # Rewrite old absolute paths even when the DB already lived in ~/.crucible.
    if not db_moved:
        _patch_db_paths(new_db, LEGACY_DATA, DATA)
    return {"migrated": bool(moved), "moved": moved, "from": str(LEGACY_DATA), "to": str(DATA)}


def disk_usage():
    """Disk used by Crucible data, broken down by folder (bytes)."""
    def size(p: Path):
        total = 0
        if p.exists():
            for f in p.rglob("*"):
                if f.is_file():
                    try:
                        total += f.stat().st_size
                    except OSError:
                        pass
        return total

    breakdown = {
        "models": size(MODELS) - size(FUSED),
        "fused": size(FUSED),
        "datasets": size(DATASETS),
        "runs": size(RUNS),
        "adapters": size(ADAPTERS),
        "exports": size(EXPORTS),
    }
    total = size(DATA)
    free = shutil.disk_usage(str(DATA) if DATA.exists() else str(Path.home())).free
    return {"data_dir": str(DATA), "total_bytes": total, "free_bytes": free,
            "breakdown": breakdown}


def slug_for_repo(repo: str) -> str:
    return repo.strip().lower().replace("/", "--").replace("_", "-")


def catalog_entry(repo: str):
    for c in CATALOG:
        if c["repo"].lower() == repo.strip().lower():
            return c
    return None
