"""Checks for the fixed 200-problem original-question baseline input."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sllm_exp.backend import Chunk
from sllm_exp.data import load_shared_baseline
from sllm_exp.run import main as run_main


DATASET = Path(__file__).resolve().parents[1] / "data/shared_baseline_train200_v1"


class SharedBaselineTests(unittest.TestCase):
    def test_fixed_dataset_is_aligned_and_gold_stays_out_of_prompts(self):
        dataset = load_shared_baseline(DATASET)
        self.assertEqual(len(dataset.rows), 200)
        self.assertEqual(dataset.protocol["budgets"], [1024, 2048, 4096])
        self.assertEqual(dataset.rows[0]["unique_id"], "math_train:prealgebra:127")
        self.assertEqual(len({row["unique_id"] for row in dataset.rows}), 200)
        self.assertEqual(set(dataset.rows[0]), {"unique_id", "problem", "answer", "prompt_ids"})

    def test_one_shared_problem_runs_with_exact_prompt_ids_and_protocol(self):
        first = load_shared_baseline(DATASET).rows[0]

        class FakeBackend:
            think_end_id = 7
            eos_ids = {0}
            bad_prompt = False
            generated = 0

            def __init__(self, model, revision, template, quantization, *args):
                self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=revision))
                self.tokenizer = SimpleNamespace(init_kwargs={})
                self.torch = SimpleNamespace(cuda=SimpleNamespace(
                    device_count=lambda: 0, get_device_name=lambda i: "fake"))
                self.model_name = model
                self.template = template
                self.quantization = quantization

            def prompt_info(self, question):
                return {"ids": [0] if self.bad_prompt else first["prompt_ids"],
                        "user_prompt": self.template.format(question=question).strip(),
                        "chat_prompt": "mock chat"}

            def encode(self, text):
                return [9]

            def decode(self, ids):
                return "".join({1: "<think>", 7: "</think>", 4: "Final answer: 90",
                                0: ""}.get(i, "?") for i in ids)

            decode_clean = decode

            def generate(self, prefix, limit, seed, stop_on_think_end=False):
                type(self).generated += 1
                return (Chunk([1, 7], "think_end", 0.1) if stop_on_think_end else
                        Chunk([4, 0], "eos", 0.2))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scorer_dir = root / "sc"
            (scorer_dir / "src/evaluation").mkdir(parents=True)
            for name in ("math500.py", "normalization.py"):
                (scorer_dir / "src/evaluation" / name).write_text("# fake scorer\n")
            args = ["--dataset-dir", str(DATASET), "--method", "bf",
                    "--num-problems", "1", "--budget", "1024", "--think-limit", "768",
                    "--max-waits", "0", "--output", str(root / "run")]
            with patch("sllm_exp.backend.HFBackend", FakeBackend), \
                 patch("sllm_exp.scoring.resolve_sc_repo", return_value=scorer_dir), \
                 patch("sllm_exp.scoring.load_shared_scorer", return_value=SimpleNamespace(
                     EVALUATION_VERSION="math500-v5-wrapped-labels")), \
                 patch("sllm_exp.scoring.score_final", return_value={
                     "correct": True, "has_answer": True, "parse_error": None}) as score_mock, \
                 patch("sllm_exp.run.version", return_value="test"):
                self.assertEqual(run_main(args), 0)
                self.assertEqual(run_main(args), 0)  # Resume without a duplicate.
                self.assertEqual(FakeBackend.generated, 2)
                self.assertIn("</think>", score_mock.call_args.args[1])
                record = json.loads((root / "run/results.jsonl").read_text().splitlines()[0])
                manifest = json.loads((root / "run/manifest.json").read_text())
                self.assertEqual(record["unique_id"], first["unique_id"])
                self.assertEqual(record["results"][0]["prompt_ids"], first["prompt_ids"])
                self.assertEqual(record["results"][0]["problem_seed"], 42)
                self.assertEqual(manifest["config"]["model"], "Qwen/Qwen3-14B")
                self.assertEqual(manifest["config"]["revision_requested"],
                                 "40c069824f4251a91eefaf281ebe4c544efd3e18")

                FakeBackend.bad_prompt = True
                args[-1] = str(root / "bad-prompt")
                with self.assertRaisesRegex(ValueError, "Prompt token IDs differ"):
                    run_main(args)
                self.assertEqual(FakeBackend.generated, 2)


if __name__ == "__main__":
    unittest.main()
