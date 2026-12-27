"""SQLite persistence for datasets, runs, votes, API keys and persisted job state."""
import hashlib
import json
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

from . import config, data_prep

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
  id TEXT PRIMARY KEY, name TEXT, filename TEXT, rows INTEGER,
  train_rows INTEGER, valid_rows INTEGER, report_json TEXT,
  created_at REAL, builtin INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, seq INTEGER,
  model_slug TEXT, model_path TEXT,
  dataset_id TEXT, dataset_name TEXT,
  iters INTEGER, lr REAL, num_layers INTEGER, batch_size INTEGER, max_seq_length INTEGER,
  status TEXT, error TEXT,
  created_at REAL, started_at REAL, finished_at REAL, duration_s REAL,
  initial_train_loss REAL, final_train_loss REAL,
  initial_val_loss REAL, final_val_loss REAL,
  verdict_json TEXT, run_dir TEXT, adapter_path TEXT, fused_path TEXT,
  trainable_params INTEGER, trainable_pct REAL,
  config_json TEXT, probe_prompt TEXT
);
CREATE TABLE IF NOT EXISTS votes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, prompt TEXT,
  base_text TEXT, adapter_text TEXT, winner TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS api_keys (
  id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT UNIQUE NOT NULL,
  label TEXT NOT NULL DEFAULT '', system_prompt TEXT NOT NULL DEFAULT '',
  created_at REAL
);
"""

API_KEY_PROMPT_MAX = 8000

DATASET_COLS = ["id", "name", "filename", "rows", "train_rows", "valid_rows",
                "report_json", "created_at", "builtin"]
RUN_COLS = ["id", "seq", "model_slug", "model_path", "dataset_id", "dataset_name",
            "iters", "lr", "num_layers", "batch_size", "max_seq_length", "status",
            "error", "created_at", "started_at", "finished_at", "duration_s",
            "initial_train_loss", "final_train_loss", "initial_val_loss",
            "final_val_loss", "verdict_json", "run_dir", "adapter_path", "fused_path",
            "trainable_params", "trainable_pct", "config_json", "probe_prompt"]


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "dataset"


class Store:
    def __init__(self, path=None):
        config.ensure_dirs()
        self.path = str(path or config.DB_PATH)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # ---------- meta ----------
    def get_meta(self, key, default=None):
        with self._lock:
            row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    def set_meta(self, key, value):
        with self._lock:
            self.conn.execute(
                "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)))
            self.conn.commit()

    # ---------- datasets ----------
    def _dataset_row(self, row):
        if not row:
            return None
        d = dict(row)
        d["report"] = json.loads(d.pop("report_json") or "{}")
        return d

    def seed_sample_dataset(self):
        """Keep the built-in sample in sync with the bundled file (user uploads are untouched)."""
        src = config.EXAMPLES / "sample-hardware-shop.jsonl"
        if not src.exists():
            return
        text = src.read_text()
        examples, report = data_prep.parse_dataset_text(text, src.name)
        if not examples:
            return
        train, valid = data_prep.split_examples(examples)
        normalized = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples)
        dest = config.DATASETS / f"{config.SAMPLE_DATASET_ID}.jsonl"
        existing = self.get_dataset(config.SAMPLE_DATASET_ID)
        if existing and dest.exists():
            try:
                if dest.read_text() == normalized:
                    return
            except OSError:
                pass
        dest.write_text(normalized)
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO datasets(id,name,filename,rows,train_rows,valid_rows,report_json,created_at,builtin)"
                " VALUES(?,?,?,?,?,?,?,?,1)",
                (config.SAMPLE_DATASET_ID, "Hardware shop Q&A (sample)", src.name,
                 len(examples), len(train), len(valid), json.dumps(report),
                 existing["created_at"] if existing else time.time()))
            self.conn.commit()

    def list_datasets(self):
        with self._lock:
            rows = self.conn.execute("SELECT * FROM datasets ORDER BY builtin DESC, created_at DESC").fetchall()
        return [self._dataset_row(r) for r in rows]

    def get_dataset(self, dataset_id):
        with self._lock:
            row = self.conn.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        return self._dataset_row(row)

    def dataset_path(self, dataset_id):
        return config.DATASETS / f"{dataset_id}.jsonl"

    def load_dataset_examples(self, dataset_id):
        p = self.dataset_path(dataset_id)
        if not p.exists():
            raise FileNotFoundError(f"dataset file missing for {dataset_id}")
        out = []
        for line in p.read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def add_dataset(self, name, filename, content, prompt_col=None, completion_col=None, system_col=None):
        examples, report = data_prep.parse_dataset_text(
            content, filename or "", prompt_col=prompt_col, completion_col=completion_col,
            system_col=system_col)
        if not examples:
            raise ValueError("no valid rows found: " + json.dumps(report))
        train, valid = data_prep.split_examples(examples)
        base = _slug(name or Path(filename or "dataset").stem)
        ds_id = base
        n = 1
        while self.get_dataset(ds_id):
            n += 1
            ds_id = f"{base}-{n}"
        dest = config.DATASETS / f"{ds_id}.jsonl"
        dest.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples))
        with self._lock:
            self.conn.execute(
                "INSERT INTO datasets(id,name,filename,rows,train_rows,valid_rows,report_json,created_at,builtin)"
                " VALUES(?,?,?,?,?,?,?,?,0)",
                (ds_id, name or ds_id, filename or "", len(examples), len(train), len(valid),
                 json.dumps(report), time.time()))
            self.conn.commit()
        return self.get_dataset(ds_id)

    def delete_dataset(self, dataset_id):
        ds = self.get_dataset(dataset_id)
        if not ds:
            return False
        if ds.get("builtin"):
            raise ValueError("built-in sample dataset cannot be deleted")
        with self._lock:
            self.conn.execute("DELETE FROM datasets WHERE id=?", (dataset_id,))
            self.conn.commit()
        self.dataset_path(dataset_id).unlink(missing_ok=True)
        return True

    # ---------- runs ----------
    def _run_row(self, row):
        if not row:
            return None
        r = dict(row)
        r["verdict"] = json.loads(r.pop("verdict_json") or "null")
        r["config"] = json.loads(r.pop("config_json") or "{}")
        return r

    def next_run_id(self):
        with self._lock:
            seq = (self.conn.execute("SELECT COALESCE(MAX(seq),0) AS m FROM runs").fetchone()["m"] or 0) + 1
        return seq, f"RUN_{seq:03d}"

    def create_run(self, model_slug, model_path, dataset_id, dataset_name, cfg, run_dir,
                   adapter_path, probe_prompt):
        seq, run_id = self.next_run_id()
        now = time.time()
        with self._lock:
            self.conn.execute(
                "INSERT INTO runs(id,seq,model_slug,model_path,dataset_id,dataset_name,iters,lr,num_layers,"
                "batch_size,max_seq_length,status,error,created_at,run_dir,adapter_path,config_json,probe_prompt)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, seq, model_slug, str(model_path), dataset_id, dataset_name,
                 cfg["iters"], cfg["learning_rate"], cfg["num_layers"], cfg["batch_size"],
                 cfg["max_seq_length"], "queued", None, now, str(run_dir), str(adapter_path),
                 json.dumps(cfg), probe_prompt))
            self.conn.commit()
        return self.get_run(run_id)

    def update_run(self, run_id, **fields):
        if not fields:
            return
        cols, vals = [], []
        for k, v in fields.items():
            if k in ("verdict", "config"):
                k = k + "_json"
                v = json.dumps(v)
            if k not in RUN_COLS:
                raise KeyError(k)
            cols.append(f"{k}=?")
            vals.append(v)
        vals.append(run_id)
        with self._lock:
            self.conn.execute(f"UPDATE runs SET {', '.join(cols)} WHERE id=?", vals)
            self.conn.commit()

    def get_run(self, run_id):
        with self._lock:
            row = self.conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._run_row(row)

    def list_runs(self):
        with self._lock:
            rows = self.conn.execute("SELECT * FROM runs ORDER BY seq DESC").fetchall()
        return [self._run_row(r) for r in rows]

    def delete_run(self, run_id):
        run = self.get_run(run_id)
        if not run:
            return False
        with self._lock:
            self.conn.execute("DELETE FROM runs WHERE id=?", (run_id,))
            self.conn.execute("DELETE FROM votes WHERE run_id=?", (run_id,))
            self.conn.commit()
        return True

    # ---------- API keys ----------
    def create_api_key(self, label="", system_prompt="", key=None):
        token = (str(key).strip() if key is not None else "crk_" + secrets.token_urlsafe(24))
        if not token:
            raise ValueError("API key cannot be empty")
        label = str(label or "").strip()[:80]
        prompt = str(system_prompt or "").strip()
        if len(prompt) > API_KEY_PROMPT_MAX:
            raise ValueError(f"System prompt is too long (max {API_KEY_PROMPT_MAX} characters)")
        with self._lock:
            try:
                self.conn.execute(
                    "INSERT INTO api_keys(key,label,system_prompt,created_at) VALUES(?,?,?,?)",
                    (token, label, prompt, time.time()))
            except sqlite3.IntegrityError:
                raise ValueError("API key already exists")
            self.conn.commit()
            row = self.conn.execute("SELECT * FROM api_keys WHERE key=?", (token,)).fetchone()
        return dict(row)

    def get_api_key(self, key):
        with self._lock:
            row = self.conn.execute("SELECT * FROM api_keys WHERE key=?", (str(key or ""),)).fetchone()
        return dict(row) if row else None

    def get_api_key_by_id(self, key_id):
        with self._lock:
            row = self.conn.execute("SELECT * FROM api_keys WHERE id=?", (key_id,)).fetchone()
        return dict(row) if row else None

    def list_api_keys(self):
        with self._lock:
            rows = self.conn.execute("SELECT * FROM api_keys ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]

    def update_api_key(self, key_id, label=None, system_prompt=None):
        row = self.get_api_key_by_id(key_id)
        if not row:
            return None
        sets, vals = [], []
        if label is not None:
            sets.append("label=?")
            vals.append(str(label).strip()[:80])
        if system_prompt is not None:
            prompt = str(system_prompt).strip()
            if len(prompt) > API_KEY_PROMPT_MAX:
                raise ValueError(f"System prompt is too long (max {API_KEY_PROMPT_MAX} characters)")
            sets.append("system_prompt=?")
            vals.append(prompt)
        if not sets:
            return row
        vals.append(key_id)
        with self._lock:
            self.conn.execute(f"UPDATE api_keys SET {', '.join(sets)} WHERE id=?", vals)
            self.conn.commit()
        return self.get_api_key_by_id(key_id)

    def delete_api_key(self, key_id):
        with self._lock:
            cur = self.conn.execute("DELETE FROM api_keys WHERE id=?", (key_id,))
            self.conn.commit()
        return cur.rowcount > 0

    def ensure_default_api_key(self):
        token = self.get_meta("default_api_key")
        row = self.get_api_key(token) if token else None
        if row:
            return row
        row = self.create_api_key(label="default")
        self.set_meta("default_api_key", row["key"])
        return row

    # ---------- votes ----------
    def add_vote(self, run_id, prompt, base_text, adapter_text, winner):
        if winner not in ("base", "adapter", "tie"):
            raise ValueError("winner must be base, adapter or tie")
        with self._lock:
            self.conn.execute(
                "INSERT INTO votes(run_id,prompt,base_text,adapter_text,winner,created_at) VALUES(?,?,?,?,?,?)",
                (run_id, prompt, base_text, adapter_text, winner, time.time()))
            self.conn.commit()
        return self.vote_summary(run_id)

    def list_votes(self, run_id):
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM votes WHERE run_id=? ORDER BY id DESC LIMIT 100", (run_id,)).fetchall()
        return [dict(r) for r in rows]

    def vote_summary(self, run_id):
        with self._lock:
            rows = self.conn.execute(
                "SELECT winner, COUNT(*) AS n FROM votes WHERE run_id=? GROUP BY winner", (run_id,)).fetchall()
        counts = {"base": 0, "adapter": 0, "tie": 0}
        for r in rows:
            counts[r["winner"]] = r["n"]
        total = sum(counts.values())
        return {
            **counts, "total": total,
            "adapter_win_rate": round(counts["adapter"] * 100.0 / total, 1) if total else None,
        }


def find_api_key(db_path, token):
    """Read-only lookup used by the standalone proxy process (sees prompt updates live)."""
    if not token or not db_path or not Path(db_path).exists():
        return None
    try:
        conn = sqlite3.connect(str(db_path), timeout=1.0)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                "SELECT id,key,label,system_prompt FROM api_keys WHERE key=?", (str(token),)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def mask_api_key(key):
    key = str(key or "")
    return f"{key[:8]}…{key[-4:]}" if len(key) > 12 else "••••"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
