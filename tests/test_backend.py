import json
import unittest

import numpy as np

from app import brain, data_prep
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


if __name__ == "__main__":
    unittest.main()
