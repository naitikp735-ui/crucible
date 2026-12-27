import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CRUCIBLE_DATA", str(ROOT / "data")))
MODELS = DATA / "models"
FUSED = MODELS / "fused"
DATASETS = DATA / "datasets"
RUNS = DATA / "runs"
ADAPTERS = DATA / "adapters"
EXPORTS = DATA / "exports"
EXAMPLES = ROOT / "examples"
STATIC = ROOT / "static"
DB_PATH = DATA / "app.db"

PYTHON = sys.executable
APP_PORT = int(os.environ.get("CRUCIBLE_PORT", "7860"))
HOST = "127.0.0.1"

# Curated catalog: small mlx-community 4-bit instruct models that fit a 16 GB Mac.
CATALOG = [
    {
        "repo": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "slug": "qwen2.5-0.5b-instruct-4bit",
        "label": "Qwen2.5 0.5B Instruct",
        "params": "0.49B",
        "quant": "4-bit",
        "size_gb": 0.28,
        "layers": 24,
        "default": True,
        "note": "Default · fast smoke model",
    },
    {
        "repo": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "slug": "qwen2.5-1.5b-instruct-4bit",
        "label": "Qwen2.5 1.5B Instruct",
        "params": "1.54B",
        "quant": "4-bit",
        "size_gb": 0.92,
        "layers": 28,
        "default": False,
        "note": "Balanced for 16 GB",
    },
    {
        "repo": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "slug": "qwen2.5-3b-instruct-4bit",
        "label": "Qwen2.5 3B Instruct",
        "params": "3.09B",
        "quant": "4-bit",
        "size_gb": 1.80,
        "layers": 36,
        "default": False,
        "note": "Upper limit for 16 GB · slow",
    },
]

MODULES = ["q", "k", "v", "o", "gate", "up", "down"]
SAMPLE_DATASET_ID = "sample-hardware-shop"


def ensure_dirs():
    for d in (DATA, MODELS, FUSED, DATASETS, RUNS, ADAPTERS, EXPORTS):
        d.mkdir(parents=True, exist_ok=True)


def slug_for_repo(repo: str) -> str:
    return repo.strip().lower().replace("/", "--").replace("_", "-")


def catalog_entry(repo: str):
    for c in CATALOG:
        if c["repo"].lower() == repo.strip().lower():
            return c
    return None
