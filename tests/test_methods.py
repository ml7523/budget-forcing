import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import csv
from types import SimpleNamespace
from unittest.mock import patch

from sllm_exp.backend import Chunk
from sllm_exp.data import load_math500, select_rows
from sllm_exp.methods import (budget_forcing, collect_reasoning_state,
                              complete_early_state, continue_from_state,
                              continue_rollouts, final_text)
from sllm_exp.run import _load_completed, _summarize
from sllm_exp.run import main as run_main
from sllm_exp.check_reference import compare_csv
from sllm_exp.scoring import extract_final_candidate
from sllm_exp.backend import HFBackend


class FakeBackend:
    think_end_id = 7
    eos_ids = {0}

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def encode(self, text):
        return {"Wait": [9], " Wait": [10]}[text]

    def decode(self, ids):
        return "".join({1: "a", 2: "b", 3: "c", 4: "42", 0: "",
                        7: "</think>", 9: "Wait", 10: " Wait"}.get(i, "?") for i in ids)

    def generate(self, prefix, limit, seed, stop_on_think_end=False):
        self.calls.append((list(prefix), limit, seed, stop_on_think_end))
        out = self.chunks.pop(0)
        assert len(out.ids) <= limit
        return out


class MethodTests(unittest.TestCase):
    def test_budget_forcing_charges_discarded_close_and_wait(self):
        b = FakeBackend([Chunk([1, 7], "think_end", 1),
                         Chunk([2, 7], "think_end", 2),
                         Chunk([4, 0], "eos", 3)])
        r = budget_forcing(b, [99], budget=10, think_limit=7, seed=42)
        self.assertEqual(r.charged_tokens, 7)  # 2 + Wait + 2 + 2
        self.assertEqual(r.generated_tokens, 6)
        self.assertEqual(r.inserted_tokens, 1)
        self.assertEqual(r.final_text, "42")
        self.assertEqual(r.finish_reason, "natural_think_end/eos")
        self.assertEqual(b.calls[1][0], [99, 1, 9])

    def test_budget_forcing_reserves_final_answer(self):
        b = FakeBackend([Chunk([1, 2, 3], "length", 1),
                         Chunk([4, 0], "eos", 2)])
        r = budget_forcing(b, [99], budget=8, think_limit=4, seed=5)
        self.assertEqual(r.charged_tokens, 6)
        self.assertEqual(r.inserted_tokens, 1)
        self.assertEqual(r.final_text, "42")
        self.assertEqual(b.calls[1][1], 4)

    def test_budget_forcing_configurable_rejections_and_wait_provenance(self):
        b = FakeBackend([Chunk([1, 9, 7], "think_end", 1),
                         Chunk([2, 7], "think_end", 1),
                         Chunk([3, 7], "think_end", 1),
                         Chunk([4, 0], "eos", 1)])
        r = budget_forcing(b, [99], budget=14, think_limit=11,
                           seed=42, max_waits=2)
        waits = [e for e in r.events if e["phase"] == "wait"]
        self.assertEqual(len(waits), 2)
        self.assertEqual([e["inserted_ids"] for e in waits], [[9], [9]])
        self.assertTrue(all(e["source"] == "budget_forcing" and
                            e["inserted_text"] == "Wait" for e in waits))
        self.assertEqual(r.events[0]["generated_ids"], [1, 9, 7])
        self.assertEqual(r.inserted_tokens, 2)
        self.assertEqual(r.generated_tokens, 9)
        self.assertEqual(r.charged_tokens, 11)
        self.assertEqual(r.final_text, "42")

    def test_budget_forcing_default_three_waits_and_think_cap_priority(self):
        chunks = [Chunk([1, 7], "think_end", 1),
                  Chunk([2, 7], "think_end", 1),
                  Chunk([3, 7], "think_end", 1),
                  Chunk([1, 7], "think_end", 1),
                  Chunk([4, 0], "eos", 1)]
        r = budget_forcing(FakeBackend(chunks), [99], budget=20,
                           think_limit=15, seed=42)
        self.assertEqual(sum(e["phase"] == "wait" for e in r.events), 3)
        self.assertEqual(r.finish_reason, "natural_think_end/eos")
        self.assertLessEqual(r.charged_tokens, 20)

        b = FakeBackend([Chunk([1, 7], "think_end", 1),
                         Chunk([2, 7], "think_end", 1),
                         Chunk([4, 0], "eos", 1)])
        capped = budget_forcing(b, [99], budget=10,
                                think_limit=7, seed=42, max_waits=5)
        self.assertEqual(sum(e["phase"] == "wait" for e in capped.events), 1)
        self.assertEqual(capped.finish_reason, "natural_think_end/eos")
        self.assertLessEqual(capped.charged_tokens, 10)

    def test_legacy_wait_text_remains_available(self):
        b = FakeBackend([Chunk([1, 7], "think_end", 1),
                         Chunk([2, 7], "think_end", 1),
                         Chunk([4, 0], "eos", 1)])
        r = budget_forcing(b, [99], budget=10, think_limit=7,
                           seed=42, wait_text=" Wait")
        self.assertEqual(b.calls[1][0], [99, 1, 10])
        self.assertEqual(next(e for e in r.events if e["phase"] == "wait")
                         ["inserted_text"], " Wait")

    def test_continue_reuses_exact_state_and_counts_shared_prefix(self):
        b = FakeBackend([Chunk([1, 2], "length", 1),
                         Chunk([3], "length", 1), Chunk([7, 4, 0], "eos", 1),
                         Chunk([3], "length", 1), Chunk([7, 4, 0], "eos", 1)])
        state, results = continue_rollouts(b, [99], budget=8,
                                           prefix_tokens=2, action_tokens=1,
                                           seed=42, k=2)
        self.assertEqual(state["prefix_ids"], [1, 2])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].charged_tokens, 6)
        self.assertEqual(results[1].final_text, "42")
        self.assertEqual(b.calls[1][0], b.calls[3][0])

    def test_continue_can_reuse_serialized_state_without_regenerating_prefix(self):
        prefix_backend = FakeBackend([Chunk([1, 2], "length", 1)])
        state = collect_reasoning_state(prefix_backend, [99], 2, 42)
        restored = json.loads(json.dumps(state))
        branch_backend = FakeBackend([
            Chunk([3], "length", 2), Chunk([7, 4, 0], "eos", 3),
            Chunk([3], "length", 4), Chunk([7, 4, 0], "eos", 5),
        ])
        results = continue_from_state(branch_backend, restored, 8, 1, 42, 2)
        self.assertEqual(len(prefix_backend.calls), 1)
        self.assertEqual(branch_backend.calls[0][0], [99, 1, 2])
        self.assertEqual(branch_backend.calls[2][0], [99, 1, 2])
        self.assertNotEqual(branch_backend.calls[0][2], branch_backend.calls[2][2])
        self.assertEqual([r.charged_tokens for r in results], [6, 6])
        self.assertEqual([r.seconds for r in results], [6, 10])
        self.assertEqual(restored, state)

    def test_continue_rejects_changed_state(self):
        state = collect_reasoning_state(FakeBackend([Chunk([1, 2], "length", 1)]),
                                        [99], 2, 42)
        state["prefix_ids"][0] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            continue_from_state(FakeBackend([]), state, 8, 1, 42)

    def test_early_think_end_finishes_answer_outside_counterfactual(self):
        b = FakeBackend([Chunk([1, 7], "think_end", 1),
                         Chunk([4, 0], "eos", 2)])
        state = collect_reasoning_state(b, [99], 4, 42)
        self.assertFalse(state["eligible_for_counterfactual"])
        self.assertEqual(continue_from_state(b, state, 8, 1, 42), [])
        result = complete_early_state(b, state, 8, 42)
        self.assertEqual(result.final_text, "42")
        self.assertEqual(result.charged_tokens, 4)
        self.assertEqual(b.calls[1][0], [99, 1, 7])

    def test_early_eos_is_scored_without_another_generation(self):
        b = FakeBackend([Chunk([1, 0], "eos", 1)])
        state = collect_reasoning_state(b, [99], 4, 42)
        result = complete_early_state(b, state, 8, 42)
        self.assertIsNone(result.final_text)
        self.assertEqual(result.finish_reason, "early_eos")
        self.assertEqual(len(b.calls), 1)

    def test_no_answer_from_unfinished_thinking(self):
        b = FakeBackend([])
        self.assertIsNone(final_text(b, [1, 2, 3]))
        self.assertEqual(final_text(b, [7, 4, 7, 0]), "42</think>")

    def test_budget_forcing_rejects_missing_think_start(self):
        b = FakeBackend([Chunk([1, 2, 3], "length", 1)])
        b.think_start_id = 6
        r = budget_forcing(b, [99], budget=8, think_limit=4, seed=5)
        self.assertEqual(r.finish_reason, "missing_think_start")
        self.assertEqual(r.inserted_tokens, 0)
        self.assertEqual(r.charged_tokens, 3)

    def test_data_slice(self):
        rows = load_math500()
        selected = select_rows(rows, 10, 100)
        self.assertEqual((selected[0][0], selected[-1][0]), (10, 109))

    def test_final_answer_line_preserves_expression(self):
        try:
            import math_verify  # noqa: F401
        except ImportError:
            self.skipTest("math-verify is not installed")
        self.assertEqual(extract_final_candidate("<think>done</think>\nFinal answer: \\frac{3}{56}<|im_end|>"),
                         r"\frac{3}{56}")
        self.assertEqual(extract_final_candidate("Answer: 56"), None)
        self.assertEqual(extract_final_candidate("Final answer:\nI am still thinking."), None)

    def test_reference_csv_question_alignment(self):
        row = load_math500()[10]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["problem_id", "unique_id", "question", "gold_answer"])
                writer.writeheader()
                writer.writerow({"problem_id": 10, "unique_id": row["unique_id"],
                                 "question": row["problem"], "gold_answer": row["answer"]})
            self.assertEqual(compare_csv(path, 10, 1)["mismatch_count"], 0)

    def test_prompt_matches_handoff_rendering_sequence(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                self.template_options = kwargs
                return "rendered chat"

            def __call__(self, text, **kwargs):
                self.text = text
                self.tokenize_options = kwargs
                return SimpleNamespace(input_ids=[SimpleNamespace(tolist=lambda: [1, 2, 3])])

        backend = HFBackend.__new__(HFBackend)
        backend.tokenizer = Tokenizer()
        backend.prompt_template = (Path(__file__).resolve().parents[1] / "prompt.txt").read_text()
        info = backend.prompt_info("2+2=?")
        self.assertEqual(info["ids"], [1, 2, 3])
        self.assertTrue(info["user_prompt"].startswith("Solve the following math problem step by step."))
        self.assertTrue(info["user_prompt"].endswith("Problem:\n2+2=?"))
        self.assertEqual(backend.tokenizer.messages, [{"role": "user", "content": info["user_prompt"]}])
        self.assertEqual(backend.tokenizer.template_options,
                         {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True})
        self.assertEqual(backend.tokenizer.tokenize_options,
                         {"add_special_tokens": False, "return_tensors": "pt"})

    def test_one_problem_record_is_resumable(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            path.write_text(json.dumps({"index": 10, "actual_model_generated_tokens": 9,
                                        "actual_input_tokens_processed": 3,
                                        "results": [{"correct": True, "has_answer": True,
                                                     "truncated": False, "charged_tokens": 9, "seconds": 1.0,
                                                     "forced_think_end": False,
                                                     "wait_interventions": 2,
                                                     "input_tokens_processed": 3,
                                                     "finish_reason": "eos"}]}) + "\n")
            self.assertEqual(_load_completed(path), {10})
            summary = _summarize(path)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertEqual(summary["total_wait_interventions"], 2)
            self.assertEqual(summary["rollouts_with_wait"], 1)
            self.assertEqual(summary["wait_intervention_distribution"], {"2": 1})

    def test_counterfactual_summary_separates_early_problems(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            common = {"actual_model_generated_tokens": 6,
                      "actual_input_tokens_processed": 10,
                      "actual_model_seconds": 3}
            scored = {"correct": True, "has_answer": True, "truncated": False,
                      "charged_tokens": 6, "seconds": 2.5,
                      "forced_think_end": False, "wait_interventions": 0,
                      "input_tokens_processed": 8, "finish_reason": "continue/eos"}
            records = [
                {**common, "index": 0,
                 "continue_state": {"eligible_for_counterfactual": True},
                 "results": [scored, {**scored, "correct": False}],
                 "early_completion": None},
                {**common, "index": 1,
                 "continue_state": {"eligible_for_counterfactual": False},
                 "results": [], "early_completion": {**scored, "correct": True}},
            ]
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            summary = _summarize(path)
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(summary["accuracy_scope"], "eligible_counterfactual_rollouts_only")
            self.assertEqual(summary["eligible_state_count"], 1)
            self.assertEqual(summary["early_completed_problems"], 1)
            self.assertEqual(summary["early_completion_accuracy"], 1)
            self.assertEqual(summary["actual_model_seconds_all_calls"], 6)

    def test_math_verify_accepts_dataset_gold(self):
        try:
            import math_verify  # noqa: F401
        except ImportError:
            self.skipTest("math-verify is not installed")
        from sllm_exp.scoring import score_final
        for index, row in enumerate(load_math500()):
            pred = "Final answer: " + row["answer"]
            self.assertTrue(score_final(row["answer"], pred, row["problem"])["correct"], index)

    def test_cli_writes_and_resumes_one_complete_problem(self):
        class RunnerBackend(FakeBackend):
            def __init__(self, *args):
                super().__init__([Chunk([1, 2, 3], "length", 1),
                                  Chunk([4, 0], "eos", 1)])
                self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-commit"))
                self.tokenizer = SimpleNamespace(init_kwargs={})
                self.torch = SimpleNamespace(cuda=SimpleNamespace(
                    device_count=lambda: 0, get_device_name=lambda i: "fake"))

            def prompt_info(self, question):
                return {"user_prompt": question, "chat_prompt": "mock chat",
                        "ids": [99]}

        with TemporaryDirectory() as tmp:
            args = ["--method", "bf", "--model", "fake-model", "--start-index", "0",
                    "--num-problems", "1", "--budget", "8", "--think-limit", "4",
                    "--output", tmp]
            with patch("sllm_exp.backend.HFBackend", RunnerBackend), \
                 patch("sllm_exp.run.version", return_value="test"), \
                 patch("sllm_exp.scoring.load_shared_scorer",
                       return_value=SimpleNamespace(EVALUATION_VERSION="test-v4")), \
                 patch("sllm_exp.scoring.score_final", return_value={
                     "correct": False, "has_answer": True, "parse_error": None}):
                self.assertEqual(run_main(args), 0)
                self.assertEqual(run_main(args), 0)
            records = (Path(tmp) / "results.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0])["results"][0]["charged_tokens"], 6)
            self.assertEqual(json.loads((Path(tmp) / "summary.json").read_text())
                             ["completed_problems"], 1)

    def test_continue_cli_saves_state_and_separates_early_completion(self):
        class RunnerBackend(FakeBackend):
            def __init__(self, *args):
                super().__init__([
                    Chunk([1, 2], "length", 1),
                    Chunk([3], "length", 2), Chunk([7, 4, 0], "eos", 3),
                    Chunk([3], "length", 4), Chunk([7, 4, 0], "eos", 5),
                    Chunk([1, 7], "think_end", 6), Chunk([4, 0], "eos", 7),
                ])
                self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash="test-commit"))
                self.tokenizer = SimpleNamespace(init_kwargs={})
                self.torch = SimpleNamespace(cuda=SimpleNamespace(
                    device_count=lambda: 0, get_device_name=lambda i: "fake"))

            def prompt_info(self, question):
                return {"user_prompt": question, "chat_prompt": "mock chat", "ids": [99]}

        with TemporaryDirectory() as tmp:
            args = ["--method", "continue", "--model", "fake-model",
                    "--start-index", "0", "--num-problems", "2",
                    "--budget", "8", "--prefix-tokens", "2",
                    "--action-tokens", "1", "--k", "2", "--output", tmp]
            with patch("sllm_exp.backend.HFBackend", RunnerBackend), \
                 patch("sllm_exp.run.version", return_value="test"), \
                 patch("sllm_exp.scoring.load_shared_scorer",
                       return_value=SimpleNamespace(EVALUATION_VERSION="test-v4")), \
                 patch("sllm_exp.scoring.score_final", return_value={
                     "correct": True, "has_answer": True, "parse_error": None}):
                self.assertEqual(run_main(args), 0)
            records = [json.loads(line) for line in
                       (Path(tmp) / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(records[0]["results"]), 2)
            self.assertEqual(records[0]["actual_model_generated_tokens"], 10)
            self.assertEqual(records[0]["actual_model_seconds"], 15)
            self.assertEqual(records[0]["results"][0]["state_sha256"],
                             records[0]["continue_state"]["state_sha256"])
            self.assertEqual(records[1]["results"], [])
            self.assertEqual(records[1]["early_completion"]["final_text"], "42")
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["scored_rollouts"], 2)
            self.assertEqual(summary["early_completed_problems"], 1)
            self.assertEqual(summary["actual_model_generated_tokens_all_calls"], 14)


if __name__ == "__main__":
    unittest.main()
