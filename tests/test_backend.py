import hashlib
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from app import brain, bundle, data_prep, eval_worker, jobs
from app.jobs import JobConflict, JobTracker


class FakeTokenizer:
    """Counts whitespace-separated words as tokens."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return text.split() if tokenize else text


def ex(q, a):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


class DataPrepTest(unittest.TestCase):
    def test_jsonl_messages_prompt_completion_and_dedupe(self):
        text = "\n".join([
            json.dumps(ex("pipe price?", "480")),
            json.dumps({"prompt": "cement?", "completion": "410"}),
            json.dumps(ex("pipe price?", "480")),           # duplicate
            json.dumps(ex("   ", "answer")),                 # empty prompt
            json.dumps({"messages": [{"role": "user", "content": "x"}]}),  # no assistant
            "not json at all",                                # invalid line
            "",
        ])
        examples, report = data_prep.parse_dataset_text(text, "shop.jsonl")
        self.assertEqual(len(examples), 2)
        self.assertEqual(report["total"], 6)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(report["dropped_duplicates"], 1)
        self.assertEqual(report["dropped_empty"], 1)
        self.assertEqual(report["dropped_invalid"], 2)
        self.assertEqual(examples[1]["messages"][0]["content"], "cement?")

    def test_csv_prompt_completion(self):
        text = 'question,answer\nPipe price?,480 rupees\nCement?,410 rupees\n'
        examples, report = data_prep.parse_dataset_text(text, "shop.csv")
        self.assertEqual(report["valid"], 2)
        self.assertEqual(examples[0]["messages"][-1]["content"], "480 rupees")

    def test_split_keeps_order_and_has_min_one_valid(self):
        examples = [ex(f"q{i}", f"a{i}") for i in range(10)]
        train, valid = data_prep.split_examples(examples, valid_ratio=0.1)
        self.assertEqual(len(train), 9)
        self.assertEqual(len(valid), 1)
        self.assertEqual(len(data_prep.split_examples(examples[:2], 0.1)[1]), 1)

    def test_plan_dataset_drops_oversized_and_counts(self):
        examples = [ex("short", "a"), ex(" ".join(["word"] * 500), "long answer")]
        plan = data_prep.plan_dataset(examples, FakeTokenizer(), max_seq_length=64)
        self.assertEqual(plan["stats"]["oversized"], 1)
        self.assertEqual(plan["stats"]["used"], 1)
        self.assertEqual(len(plan["train"]), 1)
        self.assertEqual(len(plan["valid"]), 0)
        self.assertEqual(plan["samples"][0]["masked"], "user: short")
        self.assertEqual(plan["samples"][0]["trained"], "assistant: a")

    def test_plan_dataset_sample_rows(self):
        examples = [ex(f"q{i}", f"a{i}") for i in range(12)]
        plan = data_prep.plan_dataset(examples, FakeTokenizer(), max_seq_length=128)
        self.assertEqual(len(plan["samples"]), 3)
        self.assertEqual(plan["stats"]["train_rows"], 11)
        self.assertEqual(plan["stats"]["valid_rows"], 1)

    def test_jsonl_keeps_system_from_messages_and_pair_rows(self):
        chat = {"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "pipe?"},
            {"role": "assistant", "content": "480"},
        ]}
        pair = {"system": "Price in rupees.", "prompt": "cement?", "completion": "410"}
        text = json.dumps(chat) + "\n" + json.dumps(pair) + "\n"
        examples, report = data_prep.parse_dataset_text(text, "shop.jsonl")
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["messages"][0],
                         {"role": "system", "content": "Be brief."})
        self.assertEqual(examples[1]["messages"][0],
                         {"role": "system", "content": "Price in rupees."})
        self.assertEqual(examples[1]["messages"][1]["role"], "user")
        self.assertEqual(report["with_system"], 2)

    def test_csv_system_column_auto_and_explicit(self):
        text = ("system,question,answer\n"
                "Be brief.,Pipe price?,480\n"
                ",Cement?,410\n")
        examples, report = data_prep.parse_dataset_text(text, "shop.csv")
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0]["messages"][0],
                         {"role": "system", "content": "Be brief."})
        self.assertEqual(len(examples[0]["messages"]), 3)
        self.assertEqual(len(examples[1]["messages"]), 2)
        self.assertEqual(report["with_system"], 1)

        explicit = "rules,question,answer\nUse rupees.,Pipe price?,480\n"
        examples2, _ = data_prep.parse_dataset_text(
            explicit, "shop.csv", system_col="rules")
        self.assertEqual(examples2[0]["messages"][0]["content"], "Use rupees.")
        with self.assertRaises(ValueError):
            data_prep.parse_dataset_text(explicit, "shop.csv", system_col="missing")

    def test_system_part_of_dedupe_key_and_preview(self):
        text = "\n".join([
            json.dumps({"system": "Rule A", "prompt": "q", "completion": "a"}),
            json.dumps({"system": "Rule B", "prompt": "q", "completion": "a"}),
            json.dumps({"system": "Rule A", "prompt": "q", "completion": "a"}),
        ])
        examples, report = data_prep.parse_dataset_text(text, "shop.jsonl")
        self.assertEqual(len(examples), 2)
        self.assertEqual(report["dropped_duplicates"], 1)
        plan = data_prep.plan_dataset(examples, FakeTokenizer(), max_seq_length=64)
        self.assertEqual(plan["stats"]["with_system"], 2)
        self.assertEqual(plan["samples"][0]["system"], "Rule A")
        self.assertIn("system: Rule A", plan["samples"][0]["masked"])
        self.assertNotIn("Rule A", plan["samples"][0]["trained"])

    def test_eval_worker_build_messages_keeps_system(self):
        self.assertEqual(
            eval_worker.build_eval_messages({"prompt": "hi", "system": "Rule"}),
            [{"role": "system", "content": "Rule"},
             {"role": "user", "content": "hi"}])
        self.assertEqual(eval_worker.build_eval_messages("hi"),
                         [{"role": "user", "content": "hi"}])


class BrainMathTest(unittest.TestCase):
    def test_parse_adapter_key(self):
        self.assertEqual(brain.parse_adapter_key("model.layers.12.self_attn.q_proj.lora_a"), (12, "q"))
        self.assertEqual(brain.parse_adapter_key("model.layers.0.mlp.gate_proj.lora_b"), (0, "gate"))
        self.assertEqual(brain.parse_adapter_key("model.layers.3.mlp.down_proj.lora_a"), (3, "down"))
        self.assertIsNone(brain.parse_adapter_key("some.other.key"))

    def test_module_deltas_uses_real_matrix_product(self):
        A = np.ones((4, 1), dtype=np.float32)   # (in, rank)
        B = np.ones((1, 3), dtype=np.float32)   # (rank, out)
        arrays = {
            "model.layers.0.self_attn.q_proj.lora_a": A,
            "model.layers.0.self_attn.q_proj.lora_b": B,
            "ignored": np.ones((2, 2), dtype=np.float32),
        }
        [d] = brain.module_deltas(arrays, scale=20.0 / 8.0)
        self.assertEqual(d["layer"], 0)
        self.assertEqual(d["module"], "q")
        expected = np.linalg.norm(np.ones((3, 4), dtype=np.float32) * (20.0 / 8.0))
        self.assertAlmostEqual(d["norm"], float(expected), places=4)

    def test_normalize_deltas(self):
        out = brain.normalize_deltas([
            {"layer": 0, "module": "q", "norm": 4.0},
            {"layer": 0, "module": "k", "norm": 2.0},
        ])
        self.assertEqual(out[0]["n"], 1.0)
        self.assertEqual(out[1]["n"], 0.5)
        zero = brain.normalize_deltas([{"layer": 0, "module": "q", "norm": 0.0}])
        self.assertEqual(zero[0]["n"], 0.0)

    def test_verdicts(self):
        up = brain.train_verdict([[1, 3.0], [10, 2.3], [20, 1.8], [30, 1.5], [40, 1.3]],
                                 [[1, 2.9], [10, 2.2], [20, 1.75], [30, 1.5], [40, 1.3]])
        self.assertEqual(up["code"], "improved")
        over = brain.train_verdict([[1, 2.5], [10, 2.0], [20, 1.8], [30, 1.7], [40, 1.65]],
                                   [[1, 2.4], [10, 2.0], [20, 1.9], [30, 2.05], [40, 2.3]])
        self.assertEqual(over["code"], "overfitting")
        # RUN_001 shape: validation best at step 50, final tick dipped but is +43% above best.
        run001 = brain.train_verdict(
            [[1, 4.2], [25, 1.06], [50, 0.9], [100, 0.4], [270, 0.02]],
            [[1, 4.344], [50, 2.594], [100, 3.155], [150, 3.425], [200, 3.770],
             [250, 3.894], [270, 3.712]])
        self.assertEqual(run001["code"], "overfitting")
        self.assertIn("overfitting", run001["label"])
        # A single late tick above the best is not sustained regression.
        mild = brain.train_verdict([[1, 3.0], [10, 2.0], [20, 1.5], [30, 1.2]],
                                   [[1, 2.0], [10, 1.7], [20, 1.72]])
        self.assertEqual(mild["code"], "improved")
        flat = brain.train_verdict([[1, 2.0], [10, 1.995], [20, 1.99], [30, 1.988], [40, 1.986]],
                                   [[1, 2.0], [10, 1.99], [20, 1.985]])
        self.assertEqual(flat["code"], "converged")
        worse = brain.train_verdict([[1, 1.5], [10, 1.7], [20, 1.9]], [[1, 1.5], [10, 1.8]])
        self.assertEqual(worse["code"], "worse")
        self.assertEqual(brain.train_verdict([], [])["code"], "unknown")


class JobTrackerTest(unittest.TestCase):
    def test_one_active_job_and_finish(self):
        t = JobTracker()
        t.start("train", ref="RUN_001", label="Train RUN_001")
        self.assertEqual(t.current["status"], "running")
        with self.assertRaises(JobConflict):
            t.start("fuse", ref="RUN_001", label="Fuse")
        t.update(progress={"pct": 50, "detail": "iter 20"})
        t.add_log("iter 20 loss 1.9")
        self.assertEqual(t.current["progress"]["pct"], 50)
        self.assertEqual(t.current["log_tail"][-1], "iter 20 loss 1.9")
        t.finish("done")
        self.assertEqual(t.current["status"], "done")
        # finished job no longer blocks
        t.start("serve", ref="RUN_001", label="Serve RUN_001")
        self.assertEqual(t.current["kind"], "serve")

    def test_log_tail_is_bounded(self):
        t = JobTracker()
        t.start("train", ref="x", label="x")
        for i in range(200):
            t.add_log(f"line {i}")
        self.assertLessEqual(len(t.current["log_tail"]), 120)
        self.assertEqual(t.current["log_tail"][-1], "line 199")

    def test_restore_marks_stale_running_as_failed(self):
        t = JobTracker()
        t.restore({"kind": "train", "ref": "RUN_009", "label": "Train", "status": "running",
                   "started_at": 1.0, "finished_at": None, "error": None,
                   "progress": None, "log_tail": [], "meta": {}})
        self.assertEqual(t.current["status"], "failed")
        self.assertIn("restart", t.current["error"])
        # After a stale failure a new job can start
        t.start("train", ref="RUN_010", label="Train")
        self.assertEqual(t.current["status"], "running")


class TrainCommandTest(unittest.TestCase):
    def test_build_train_cmd_includes_rank_grad_accum_and_resume(self):
        run = {
            "id": "RUN_042", "model_path": "/models/base", "run_dir": "/runs/RUN_042",
            "adapter_path": "/adapters/RUN_042", "iters": 120,
            "config": {
                "iters": 120, "learning_rate": 0.0001, "num_layers": 16, "batch_size": 1,
                "max_seq_length": 512, "save_every": 20, "steps_per_report": 5,
                "steps_per_eval": 20, "seed": 7, "rank": 16, "grad_accumulation_steps": 4,
                "resume_adapter_file": "/runs/RUN_001/checkpoints/step_0020.safetensors",
            },
        }
        cmd = jobs.build_train_cmd(run)
        self.assertEqual(cmd[cmd.index("--rank") + 1], "16")
        self.assertEqual(cmd[cmd.index("--grad-accumulation-steps") + 1], "4")
        self.assertEqual(cmd[cmd.index("--seed") + 1], "7")
        self.assertEqual(cmd[cmd.index("--resume-adapter-file") + 1],
                         "/runs/RUN_001/checkpoints/step_0020.safetensors")
        self.assertIn("--mask-prompt", cmd)


class CheckpointValLossTest(unittest.TestCase):
    def test_pairs_step_with_nearest_real_validation_point(self):
        valid = [[0, 5.3282], [49, 2.50569], [99, 2.38417], [299, 1.81408], [349, float("nan")]]
        self.assertEqual(jobs.checkpoint_val_loss(50, valid), 2.50569)
        self.assertEqual(jobs.checkpoint_val_loss(100, valid), 2.38417)
        self.assertEqual(jobs.checkpoint_val_loss(300, valid), 1.81408)
        self.assertEqual(jobs.checkpoint_val_loss(0, valid), 5.3282)

    def test_does_not_attach_unrelated_or_invalid_points(self):
        valid = [[0, 5.3], [49, 2.5], [349, float("nan")]]
        self.assertIsNone(jobs.checkpoint_val_loss(150, valid))
        self.assertIsNone(jobs.checkpoint_val_loss(350, valid))
        self.assertIsNone(jobs.checkpoint_val_loss("final", valid))
        self.assertIsNone(jobs.checkpoint_val_loss(50, []))


class PeftConversionTest(unittest.TestCase):
    def test_mlx_adapter_is_transposed_and_alpha_matches_mlx_scale(self):
        from safetensors.numpy import load_file, save, save_file
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "adapters.safetensors"
            # MLX: lora_a [in=6, r=4], lora_b [r=4, out=5]
            a = np.arange(24, dtype=np.float32).reshape(6, 4)
            b = np.arange(20, dtype=np.float32).reshape(4, 5)
            save_file({
                "model.layers.2.self_attn.q_proj.lora_a": a,
                "model.layers.2.self_attn.q_proj.lora_b": b,
                "model.layers.2.mlp.down_proj.lora_a": a,
                "model.layers.2.mlp.down_proj.lora_b": b,
            }, str(src))
            tensors, modules, layers, rank = bundle.mlx_adapter_to_peft(src)
            self.assertEqual(rank, 4)
            self.assertEqual(layers, [2])
            self.assertEqual(modules, ["down_proj", "q_proj"])
            name_a = "base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight"
            name_b = "base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight"
            self.assertEqual(tensors[name_a].shape, (4, 6))
            self.assertEqual(tensors[name_b].shape, (5, 4))
            self.assertEqual(tensors[name_a].dtype, np.float16)
            np.testing.assert_array_equal(tensors[name_a], a.T.astype(np.float16))
            np.testing.assert_array_equal(tensors[name_b], b.T.astype(np.float16))
            # Round-trip with safetensors bytes, as export_bundle does.
            raw = save(tensors)
            tmp2 = Path(td) / "out.safetensors"
            tmp2.write_bytes(raw)
            loaded = load_file(str(tmp2))
            self.assertEqual(set(loaded.keys()), set(tensors.keys()))

    def test_peft_config_and_base_mapping(self):
        run = {"id": "RUN_009", "model_slug": "qwen2.5-1.5b-instruct-4bit",
               "config": {"iters": 300, "learning_rate": 1e-4, "num_layers": 8, "rank": 16,
                          "batch_size": 1, "max_seq_length": 512}}
        cfg = bundle.peft_adapter_config(run, ["q_proj", "v_proj"], 16)
        self.assertEqual(cfg["r"], 16)
        self.assertEqual(cfg["lora_alpha"], 320.0)
        self.assertEqual(cfg["base_model_name_or_path"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(bundle.base_hf_repo({"model_slug": "qwen2.5-0.5b-instruct-4bit"}), "Qwen/Qwen2.5-0.5B-Instruct")
        self.assertEqual(bundle.base_hf_repo({"model_slug": "custom", "config": {}}), "custom")

    def test_unknown_tensor_key_is_rejected(self):
        from safetensors.numpy import save_file
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "bad.safetensors"
            save_file({"lm_head.weight": np.zeros((2, 2), dtype=np.float16)}, str(src))
            with self.assertRaises(ValueError):
                bundle.mlx_adapter_to_peft(src)


class FakeStore:
    def __init__(self, path):
        self.path = Path(path)

    def dataset_path(self, dataset_id):
        return self.path

    def list_votes(self, run_id):
        return []


class ProofTest(unittest.TestCase):
    def _make_run(self, td):
        root = Path(td)
        run_dir = root / "run"
        adapter_dir = root / "adapter"
        (run_dir / "checkpoints").mkdir(parents=True)
        adapter_dir.mkdir()
        train = [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}] * 9
        valid = [{"messages": [{"role": "user", "content": "v"}, {"role": "assistant", "content": "b"}]}]
        (run_dir / "train.jsonl").write_text("\n".join(json.dumps(x) for x in train) + "\n")
        (run_dir / "valid.jsonl").write_text("\n".join(json.dumps(x) for x in valid) + "\n")
        ds = root / "dataset.jsonl"
        ds.write_text("\n".join(json.dumps(x) for x in train + valid) + "\n")
        ds_hash = hashlib.sha256(ds.read_bytes()).hexdigest()[:16]
        (run_dir / "config.json").write_text(json.dumps({
            "iters": 20, "learning_rate": 1e-4, "num_layers": 2, "batch_size": 1,
            "max_seq_length": 128, "rank": 4, "grad_accumulation_steps": 2,
            "dataset_hash": ds_hash, "train_rows": 9, "valid_rows": 1,
        }))
        (run_dir / "metrics.json").write_text(json.dumps({
            "train": [[1, 3.0], [5, 2.5]], "valid": [[5, 2.7]],
            "checkpoints": [{"step": 10, "filename": "step_0010.safetensors"}],
            "best_checkpoint": {"step": 10, "val_loss": 2.6},
        }))
        (run_dir / "brain.json").write_text(json.dumps({"snapshots": [{"step": 10}]}))
        (run_dir / "trainer.log").write_text("@@C@@ first line\nplain trainer line\n@@C@@ last line\n")
        (adapter_dir / "adapters.safetensors").write_bytes(b"fake-adapter-bytes")
        (run_dir / "checkpoints" / "step_0010.safetensors").write_bytes(b"step-10")
        run = {
            "id": "RUN_100", "model_slug": "qwen2.5-0.5b-instruct-4bit",
            "model_path": "/models/qwen2.5-0.5b-instruct-4bit",
            "dataset_id": "ds-1", "dataset_name": "Test", "dataset_path": str(ds),
            "run_dir": str(run_dir), "adapter_path": str(adapter_dir),
            "fused_path": None, "iters": 20, "status": "done", "duration_s": 4.2,
            "created_at": 100.0, "started_at": 101.0, "finished_at": 105.2,
            "trainable_params": 1234, "trainable_pct": 0.5,
            "config": json.loads((run_dir / "config.json").read_text()),
        }
        return run, run_dir, adapter_dir, ds

    def test_proof_without_fused_is_all_ok_and_hashes_are_real(self):
        with tempfile.TemporaryDirectory() as td:
            run, run_dir, adapter_dir, ds = self._make_run(td)
            proof = bundle.build_proof(run, FakeStore(ds))
            self.assertTrue(proof["all_ok"], proof["checks"])
            self.assertNotIn("fused_exists", proof["checks"])
            self.assertEqual(proof["fused"], {"exists": False, "matches_active": None, "stale": False, "checkpoint": None})
            self.assertIn("--rank 4", proof["commands"]["train"])
            self.assertIn("--grad-accumulation-steps 2", proof["commands"]["train"])
            self.assertIsNone(proof["commands"]["serve_fused"])
            by_group = {a["group"]: a for a in proof["artifacts"]}
            self.assertIn("adapter", by_group)
            art = next(a for a in proof["artifacts"] if a["path"].endswith("adapters.safetensors"))
            self.assertEqual(art["sha256"], hashlib.sha256(b"fake-adapter-bytes").hexdigest())
            self.assertEqual(proof["logs"]["raw_total_lines"], 3)
            self.assertEqual(proof["logs"]["raw_first"][0], "@@C@@ first line")
            self.assertEqual(proof["logs"]["raw_last"][-1], "@@C@@ last line")
            self.assertEqual(proof["dataset"]["train_rows"], 9)
            self.assertTrue(proof["checks"]["dataset_hash_matches"])

    def test_proof_flags_stale_fused_copy(self):
        with tempfile.TemporaryDirectory() as td:
            run, run_dir, adapter_dir, ds = self._make_run(td)
            fused = Path(td) / "fused"
            fused.mkdir()
            (fused / "config.json").write_text("{}")
            (fused / "model.safetensors").write_bytes(b"weights")
            (fused / ".cache").mkdir()
            (fused / ".cache" / "huggingface").mkdir()
            (fused / ".cache" / "huggingface" / "x").write_text("cache should not be listed")
            run["fused_path"] = str(fused)
            run["config"]["fused_checkpoint"] = 10
            run["config"]["active_checkpoint"] = "final"
            proof = bundle.build_proof(run, FakeStore(ds))
            self.assertFalse(proof["checks"]["fused_matches_active_checkpoint"])
            self.assertFalse(proof["all_ok"])
            self.assertTrue(proof["fused"]["exists"])
            self.assertTrue(proof["fused"]["stale"])
            self.assertFalse(any(".cache" in a["path"] for a in proof["artifacts"]))
            self.assertIn("--model", proof["commands"]["serve_fused"])
            # Matching active checkpoint makes proof pass again.
            run["config"]["active_checkpoint"] = 10
            proof2 = bundle.build_proof(run, FakeStore(ds))
            self.assertTrue(proof2["all_ok"], proof2["checks"])
            self.assertTrue(proof2["fused"]["matches_active"])


class ApiKeysTest(unittest.TestCase):
    def test_api_key_store_crud_and_lookup(self):
        from app.db import Store, find_api_key
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "test.db")
            default = store.ensure_default_api_key()
            self.assertTrue(default["key"].startswith("crk_"))
            self.assertEqual(store.ensure_default_api_key()["key"], default["key"])
            created = store.create_api_key(label="Shop bot", system_prompt=" Answer in Hindi. ")
            self.assertEqual(created["system_prompt"], "Answer in Hindi.")
            self.assertEqual(find_api_key(store.path, created["key"])["system_prompt"],
                             "Answer in Hindi.")
            updated = store.update_api_key(created["id"], system_prompt="New rule", label="Bot")
            self.assertEqual(updated["system_prompt"], "New rule")
            self.assertEqual(updated["label"], "Bot")
            self.assertEqual(find_api_key(store.path, created["key"])["system_prompt"], "New rule")
            self.assertEqual(len(store.list_api_keys()), 2)
            with self.assertRaises(ValueError):
                store.create_api_key(key=created["key"])
            with self.assertRaises(ValueError):
                store.update_api_key(created["id"], system_prompt="x" * 8001)
            self.assertTrue(store.delete_api_key(created["id"]))
            self.assertIsNone(find_api_key(store.path, created["key"]))
            self.assertIsNone(find_api_key(str(Path(td) / "missing.db"), "crk_nope"))

    def test_proxy_auth_injects_and_merges_system_prompts(self):
        from fastapi.testclient import TestClient
        from app.api_proxy import create_app
        from app.db import Store

        records = []

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                raw = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self._send({"object": "list", "data": [{"id": "default_model"}]})

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                records.append((self.path, body))
                self._send({"id": "chatcmpl-test", "object": "chat.completion",
                            "model": body.get("model"),
                            "choices": [{"index": 0, "message": {
                                "role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                store = Store(Path(td) / "test.db")
                k1 = store.create_api_key(label="shop", system_prompt="Always answer in Hindi.")
                k2 = store.create_api_key(label="plain")
                proxy = create_app(f"http://127.0.0.1:{upstream.server_address[1]}",
                                   db_path=store.path)
                with TestClient(proxy) as client:
                    no_auth = client.post("/v1/chat/completions", json={
                        "model": "x", "messages": [{"role": "user", "content": "hi"}]})
                    self.assertEqual(no_auth.status_code, 401)

                    h1 = {"Authorization": f"Bearer {k1['key']}"}
                    r = client.post("/v1/chat/completions", headers=h1, json={
                        "model": "gpt-x",
                        "messages": [{"role": "system", "content": "Client rule."},
                                     {"role": "user", "content": "hi"}]})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.json()["model"], "crucible")
                    path, sent = records[-1]
                    self.assertEqual(path, "/v1/chat/completions")
                    self.assertEqual(sent["model"], "default_model")
                    self.assertEqual(sent["messages"], [
                        {"role": "system", "content": "Always answer in Hindi.\n\nClient rule."},
                        {"role": "user", "content": "hi"}])

                    # Prompt edits are seen live without restarting the proxy.
                    store.update_api_key(k1["id"], system_prompt="Second rule.")
                    client.post("/v1/chat/completions", headers=h1, json={
                        "model": "x", "messages": [{"role": "user", "content": "hi"}]})
                    self.assertEqual(records[-1][1]["messages"][0],
                                     {"role": "system", "content": "Second rule."})

                    # Empty saved prompt leaves client messages untouched.
                    r = client.post("/v1/chat/completions",
                                    headers={"Authorization": f"Bearer {k2['key']}"}, json={
                                        "model": "x", "messages": [
                                            {"role": "system", "content": "Client only."},
                                            {"role": "user", "content": "hi"}]})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(records[-1][1]["messages"], [
                        {"role": "system", "content": "Client only."},
                        {"role": "user", "content": "hi"}])

                    # Only chat completions get the server prompt.
                    client.post("/v1/completions", headers=h1, json={"model": "x", "prompt": "hi"})
                    self.assertEqual(records[-1][0], "/v1/completions")
                    self.assertNotIn("messages", records[-1][1])

                    # Keys created while the proxy is running work immediately.
                    k3 = store.create_api_key(system_prompt="Third key.")
                    r = client.post("/v1/chat/completions",
                                    headers={"Authorization": f"Bearer {k3['key']}"}, json={
                                        "model": "x", "messages": [{"role": "user", "content": "hi"}]})
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(records[-1][1]["messages"][0]["content"], "Third key.")

                    models = client.get("/v1/models", headers=h1)
                    self.assertEqual(models.status_code, 200)
                    self.assertEqual(models.json()["data"][0]["id"], "crucible")
        finally:
            upstream.shutdown()
            upstream.server_close()


class JobRestoreTest(unittest.TestCase):
    def test_restore_drops_stale_serve_job(self):
        with tempfile.TemporaryDirectory() as td:
            from app.db import Store
            store = Store(Path(td) / "test.db")
            store.set_meta("current_job", {"kind": "serve", "ref": "model:x", "label": "Serve x",
                                           "status": "done", "started_at": 1.0, "finished_at": 2.0,
                                           "error": None, "progress": None, "log_tail": [], "meta": {}})
            mgr = jobs.JobManager(store)
            self.assertIsNone(mgr.snapshot())
            self.assertIsNone(mgr.serve_public())
            self.assertIsNone(store.get_meta("current_job"))


class Phase1to3Test(unittest.TestCase):
    def test_multi_turn_rows_and_preference_rows(self):
        text = "\n".join([
            json.dumps(ex("hi", "hello")),
            json.dumps({"messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "pipe price?"},
                {"role": "assistant", "content": "480"},
                {"role": "user", "content": "and cement?"},
                {"role": "assistant", "content": "410"},
            ]}),
            json.dumps({"messages": [{"role": "user", "content": "a"},
                                     {"role": "assistant", "content": "b"},
                                     {"role": "user", "content": "c"}]}),
        ])
        examples, report = data_prep.parse_dataset_text(text, "x.jsonl")
        self.assertEqual(len(examples), 2)
        self.assertEqual(report["multi_turn"], 1)
        self.assertEqual(report["with_system"], 1)
        plan = data_prep.plan_dataset(examples, FakeTokenizer(), 512)
        multi = next(s for s in plan["samples"] if s["multi_turn"])
        self.assertTrue(multi["note"].startswith("Multi-turn"))
        self.assertEqual(multi["system"], "Be brief.")

        pref, rep = data_prep.parse_dataset_text(json.dumps({
            "prompt": "q", "chosen": "good", "rejected": "bad", "system": "S"}), "p.jsonl")
        self.assertEqual(rep["preference_rows"], 1)
        rows = data_prep.preference_rows(pref)
        self.assertEqual(rows, [{"prompt": "System: S\n\nq", "chosen": "good", "rejected": "bad"}])

        csv_pref = "prompt,chosen,rejected\nq,good,bad\n"
        pex, prep = data_prep.parse_dataset_text(csv_pref, "p.csv")
        self.assertEqual(prep["preference_rows"], 1)
        self.assertEqual(data_prep.preference_rows(pex)[0]["chosen"], "good")

    def test_data_maker_prompt_and_parse(self):
        prompt = data_prep.data_maker_prompt("Pipe is 480.", '{"messages":[]}', 30)
        self.assertIn("30 NEW conversations", prompt)
        for phrase in ("follow-up", "missing from the documents", "off-topic", "JSON Lines"):
            self.assertIn(phrase, prompt)
        fenced = "```jsonl\n" + json.dumps(ex("q", "a")) + "\n```"
        examples, report = data_prep.parse_generated_conversations(fenced)
        self.assertEqual(len(examples), 1)
        self.assertEqual(report["valid"], 1)
        self.assertEqual(data_prep.parse_generated_conversations("not json")[0], [])

    def test_data_maker_count_positive_and_no_cap(self):
        self.assertEqual(data_prep.parse_conversation_count(500), 500)
        self.assertEqual(data_prep.parse_conversation_count("250"), 250)
        self.assertEqual(data_prep.parse_conversation_count(None), 24)
        for bad in (0, -5, 1.5, "many", True):
            with self.assertRaises(ValueError):
                data_prep.parse_conversation_count(bad)
        prompt = data_prep.data_maker_prompt("Doc text.", "", 500)
        self.assertIn("500 NEW conversations", prompt)
        self.assertIn("exactly 500 complete conversations", prompt)

    def test_large_paste_parses_every_valid_row(self):
        rows = [ex(f"Question {i}?", f"Answer {i}.") for i in range(250)]
        text = "\n".join(json.dumps(r) for r in rows)
        examples, report = data_prep.parse_generated_conversations(text)
        self.assertEqual(len(examples), 250)
        self.assertEqual(report["valid"], 250)
        self.assertEqual(report["dropped_duplicates"], 0)
        self.assertEqual(report["dropped_invalid"], 0)
        # A fenced JSON array also keeps all rows.
        fenced = "```json\n" + json.dumps(rows[:194]) + "\n```"
        examples2, report2 = data_prep.parse_generated_conversations(fenced)
        self.assertEqual(len(examples2), 194)
        self.assertEqual(report2["valid"], 194)

    def test_paste_500_and_cut_off_row_is_flagged(self):
        rows = [ex(f"P{i}?", f"A{i}.") for i in range(500)]
        text = "\n".join(json.dumps(r) for r in rows)
        examples, report = data_prep.parse_generated_conversations(text)
        self.assertEqual((len(examples), report["valid"], report["dropped_invalid"]), (500, 500, 0))
        # A chat reply cut off mid-row keeps all complete rows and marks the tail invalid.
        cut = "\n".join(json.dumps(r) for r in rows[:94]) + "\n" + json.dumps(rows[94])[:40]
        examples2, report2 = data_prep.parse_generated_conversations(cut)
        self.assertEqual((len(examples2), report2["valid"], report2["dropped_invalid"]), (94, 94, 1))

    def test_datamaker_endpoints_keep_large_count(self):
        import os
        import subprocess
        import sys
        script = r"""
import json
from fastapi.testclient import TestClient
from app import main

seen = {}
def fake_generate(provider, api_key, model, prompt, base_url=None):
    seen["prompt"] = prompt
    return json.dumps({"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]}), "fake-model"

main._cloud_generate = fake_generate
with TestClient(main.app) as client:
    assert client.get("/api/state").json()["datasets"] == [], "no sample dataset should be seeded at startup"
    from app import config
    legacy_file = config.DATASETS / "sample-hardware-shop.jsonl"
    legacy_file.write_text('{"messages":[]}\n')
    main.store.conn.execute(
        "INSERT INTO datasets(id,name,filename,rows,train_rows,valid_rows,report_json,created_at,builtin)"
        " VALUES('sample-hardware-shop','Hardware shop Q&A (sample)','sample-hardware-shop.jsonl',1,1,0,'{}',1.0,1)")
    main.store.conn.execute(
        "INSERT INTO datasets(id,name,filename,rows,train_rows,valid_rows,report_json,created_at,builtin)"
        " VALUES('user-ds','My data','my.jsonl',1,1,0,'{}',1.0,0)")
    main.store.conn.commit()
    main.store.remove_legacy_sample_dataset()
    assert main.store.get_dataset("sample-hardware-shop") is None and not legacy_file.exists()
    assert main.store.get_dataset("user-ds") is not None
    main.store.delete_dataset("user-ds")
    r = client.post("/api/datamaker/prompt", json={"documents": "Doc text.", "count": 500})
    assert r.status_code == 200, r.text
    p = r.json()
    r2 = client.post("/api/datamaker/generate", json={
        "documents": "Doc text.", "count": 500, "api_key": "sk-test"})
    assert r2.status_code == 200, r2.text
    g = r2.json()
    bad = client.post("/api/datamaker/prompt", json={"documents": "Doc text.", "count": 0})
    rows = [json.dumps({"messages": [
        {"role": "user", "content": f"Q{i}?"},
        {"role": "assistant", "content": f"A{i}."},
    ]}) for i in range(500)]
    pasted = client.post("/api/datamaker/parse", json={"text": "\n".join(rows)})
    assert pasted.status_code == 200, pasted.text
    cut = client.post("/api/datamaker/parse", json={
        "text": "\n".join(rows[:94]) + "\n" + rows[94][:30]})
    assert cut.status_code == 200, cut.text
    print(json.dumps({
        "prompt_count": p["count"],
        "prompt_has_500": "500 NEW conversations" in p["prompt"],
        "generate_prompt": seen["prompt"],
        "generate_examples": len(g["examples"]),
        "bad_status": bad.status_code,
        "parsed_500": pasted.json()["report"]["valid"],
        "cut_valid": cut.json()["report"]["valid"],
        "cut_invalid": cut.json()["report"]["dropped_invalid"],
    }))
"""
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "CRUCIBLE_DATA": td}
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(data["prompt_count"], 500)
        self.assertTrue(data["prompt_has_500"])
        self.assertIn("500 NEW conversations", data["generate_prompt"])
        self.assertEqual(data["generate_examples"], 1)
        self.assertEqual(data["bad_status"], 400)
        self.assertEqual(data["parsed_500"], 500)
        self.assertEqual((data["cut_valid"], data["cut_invalid"]), (94, 1))

    def test_data_maker_prompt_quality_rules(self):
        prompt = data_prep.data_maker_prompt("Pipe is 480.", '{"messages":[]}', 24)
        for phrase in ("about 60%", "about 20%", "about 10%", "One new fact",
                       "Paraphrase", "According to the document", "As an AI",
                       "near-duplicate", "check silently"):
            self.assertIn(phrase, prompt)

    def test_test_question_prompt_from_dataset(self):
        examples = [ex("PVC pipe price?", "480"), ex("Do you deliver to Pune?", "Yes, 2 days.")]
        prompt = data_prep.test_question_prompt("Shop data", examples, 8)
        for phrase in ("about 8 NEW test questions", "do NOT copy", "NOT covered",
                       "JSON Lines", '"prompt"', '"expected"', "Shop data", "PVC pipe price?",
                       "conditions", "comparisons", "how-to", "exceptions"):
            self.assertIn(phrase, prompt)
        self.assertIn("2 of 2 rows shown", prompt)
        big = [ex(f"q{i}", "a" * 50) for i in range(200)]
        capped = data_prep.test_question_prompt("Big", big, 12, max_rows=5)
        self.assertIn("5 of 200 rows shown", capped)

    def test_model_fit_labels(self):
        self.assertEqual(jobs.model_fit(0.3, 16)["fit_label"], "Fits easily")
        self.assertEqual(jobs.model_fit(4.3, 16)["fit_label"], "Tight")
        self.assertEqual(jobs.model_fit(4.3, 8)["fit_label"], "Too big")
        self.assertEqual(jobs.model_fit(None, 16)["fit"], "unknown")

    def test_store_test_sets_feedback_logs_and_limits(self):
        from app.db import Store, log_api_request
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "test.db")
            ts = store.add_test_set("My test", [
                {"prompt": "q1", "system": "", "expected": ""},
                {"prompt": "q2", "system": "S", "expected": "a2"},
            ])
            self.assertEqual(len(store.list_test_sets()), 1)
            self.assertEqual(store.get_test_set(ts["id"])["items"][1]["expected"], "a2")
            store.set_test_mark("RUN_1", ts["id"], "k1", "trained", True)
            store.set_test_mark("RUN_1", ts["id"], "k1", "base", False)
            store.set_test_mark("RUN_1", ts["id"], "k1", "trained", False)
            marks = {m["column_name"]: m["passed"] for m in store.list_test_marks("RUN_1", ts["id"])}
            self.assertEqual(marks, {"trained": 0, "base": 0})
            with self.assertRaises(ValueError):
                store.set_test_mark("RUN_1", ts["id"], "k1", "nope", True)
            self.assertTrue(store.delete_test_set(ts["id"]))
            self.assertEqual(store.list_test_marks("RUN_1", ts["id"]), [])

            up = store.add_feedback("RUN_1", "run:RUN_1", "q1", "good answer", kind="up",
                                    system_prompt="S")
            ed = store.add_feedback("RUN_1", "run:RUN_1", "q2", "wrong", kind="edited",
                                    edited="right answer")
            with self.assertRaises(ValueError):
                store.add_feedback("", "", "q", "a", kind="down")
            examples = store.feedback_examples(kinds=("up", "edited"))
            self.assertEqual(len(examples), 2)
            up_ex = next(e for e in examples if e["messages"][-2]["content"] == "q1")
            self.assertEqual(up_ex["messages"][0], {"role": "system", "content": "S"})
            pref = store.feedback_examples(kinds=("edited",), include_preference=True)
            self.assertEqual(pref, [{"prompt": "q2", "chosen": "right answer", "rejected": "wrong"}])
            self.assertTrue(store.delete_feedback(ed["id"]))
            self.assertEqual(len(store.list_feedback()), 1)

            row = store.create_api_key(label="limited", daily_limit=2)
            log_api_request(store.path, row["id"], "limited", "POST", "/v1/chat/completions",
                                  "q", "I don't know", 200, 10)
            self.assertEqual(store.usage_today(row["id"]), 1)
            logs = store.list_api_logs()
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["unanswered"], 1)
            self.assertEqual(len(store.list_unanswered()), 1)
            updated = store.mark_request(logs[0]["id"], unanswered=False, manual=True)
            self.assertEqual(updated["unanswered"], 0)
            self.assertEqual(store.list_unanswered(), [])
            self.assertEqual(store.clear_api_logs(), 1)
            self.assertEqual(store.list_api_logs(), [])
            with self.assertRaises(ValueError):
                store.create_api_key(label="bad", daily_limit="many")
            for _ in range(3):
                log_api_request(store.path, row["id"], "limited", "POST", "/v1/chat/completions",
                                      "q", "done", 200, 5)
            self.assertEqual(store.usage_today(row["id"]), 3)

    def test_proxy_daily_limit_returns_429_and_logs(self):
        from fastapi.testclient import TestClient
        from app.api_proxy import create_app
        from app.db import Store

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                raw = json.dumps({"model": body.get("model"), "choices": [{"message": {
                    "role": "assistant", "content": "I do not know that."}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                store = Store(Path(td) / "test.db")
                key = store.create_api_key(label="cap", daily_limit=1)
                proxy = create_app(f"http://127.0.0.1:{upstream.server_address[1]}", db_path=store.path)
                with TestClient(proxy) as client:
                    h = {"Authorization": f"Bearer {key['key']}"}
                    body = {"model": "x", "messages": [{"role": "user", "content": "unknown?"}]}
                    r1 = client.post("/v1/chat/completions", headers=h, json=body)
                    self.assertEqual(r1.status_code, 200)
                    r2 = client.post("/v1/chat/completions", headers=h, json=body)
                    self.assertEqual(r2.status_code, 429)
                    logs = store.list_api_logs()
                    self.assertEqual(len(logs), 1)
                    self.assertEqual(logs[0]["unanswered"], 1)
                    self.assertEqual(logs[0]["status"], 200)
        finally:
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
