"""Shared state/outcome contract for Continue and Budget Forcing."""

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sllm_exp.backend import Chunk
from sllm_exp.controller_actions import (budget_forcing_action, continue_action,
                                         run_action)
from sllm_exp.run_shared_states import load_states, main as run_shared_main


class Backend:
    think_start_id = 1
    think_end_id = 7
    eos_ids = {0}
    model_name = "test-model"
    quantization = "none"
    enable_thinking = True

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def model_revision(self):
        return None

    def tokenizer_fingerprint(self):
        return "test-tokenizer"

    def generation_signature(self):
        return "test-generation"

    def encode(self, text):
        assert text == " Wait"
        return [8]

    def decode(self, ids):
        pieces = {0: "<|im_end|>", 1: "<think>", 2: "reason", 3: "more",
                  4: "Final answer: ", 5: "42", 7: "</think>", 8: " Wait"}
        return "".join(pieces.get(i, "?") for i in ids)

    def decode_clean(self, ids):
        return self.decode(ids).replace("<|im_end|>", "")

    def generate(self, prefix, limit, seed, stop_on_think_end=False, **sampling):
        self.calls.append((list(prefix), limit, seed, stop_on_think_end, sampling))
        chunk = self.chunks.pop(0)
        assert len(chunk.ids) <= limit
        return chunk


def make_state():
    return {"state_id": "s001", "problem_id": "math_123", "prompt_ids": [99],
            "prefix_ids": [1, 2], "total_budget": 10, "spent_tokens": 2,
            "question": "What is 6 times 7?", "model_name": "test-model",
            "model_revision": None, "tokenizer_fingerprint": "test-tokenizer",
            "generation_signature": "test-generation", "enable_thinking": True,
            "has_thinking_end": False, "gold_answer": "do not give to action"}


class ControllerActionTests(unittest.TestCase):
    def test_continue_then_common_finisher_uses_exact_prefix_and_historical_cost(self):
        state = make_state()
        state["spent_tokens"] = 4  # Two previously discarded tokens still count.
        original = copy.deepcopy(state)
        backend = Backend([Chunk([3], "length", 1.0),
                           Chunk([7, 4, 5, 0], "eos", 2.0)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 2}, seed=43)
        self.assertEqual(state, original)
        self.assertEqual(backend.calls[0][0], [99, 1, 2])
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3])
        self.assertEqual(result["final_answer"], "42")
        self.assertTrue(result["done"])
        self.assertEqual(result["delta_generated_tokens"], 5)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["delta_charged_tokens"], 5)
        self.assertEqual(result["total_charged_tokens"], 9)
        self.assertEqual(result["spent_tokens_before_action"], 4)
        self.assertEqual(result["remaining_tokens_before_action"], 6)
        self.assertEqual(result["remaining_tokens_after_action"], 5)
        self.assertEqual(result["remaining_tokens_after_rollout"], 1)
        self.assertEqual([t["phase"] for t in result["traces"]],
                         ["continue_action", "common_finish"])
        self.assertEqual(result["evaluation_version"], "math500-v5-wrapped-labels")

    def test_continue_single_step_can_be_used_by_controller(self):
        state = make_state()
        backend = Backend([Chunk([3], "length", 1.0)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 2, "finish": False}, seed=43)
        self.assertFalse(result["done"])
        self.assertEqual(result["finish_reason"], "action_step_complete")
        self.assertEqual(result["traces"][0]["prefix_ids"], [1, 2, 3])
        self.assertEqual(result["total_charged_tokens"], 3)
        self.assertEqual(len(backend.calls), 1)

    def test_action_answer_skips_common_finisher(self):
        backend = Backend([Chunk([7, 4, 5, 0], "eos", 1.0)])
        result = run_action(backend, make_state(), action="continue",
                            protocol={"action_budget": 5}, seed=43)
        self.assertTrue(result["done"])
        self.assertEqual(result["final_answer"], "42")
        self.assertEqual(result["finish_reason"], "answer_found")
        self.assertEqual(len(result["traces"]), 1)
        self.assertEqual(len(backend.calls), 1)

    def test_bf_charges_rejected_close_wait_and_forced_close(self):
        state = make_state()
        backend = Backend([Chunk([3, 7], "think_end", 1.0),
                           Chunk([3], "length", 2.0),
                           Chunk([4, 5, 0], "eos", 3.0)])
        step = budget_forcing_action(state, Backend([
            Chunk([3, 7], "think_end", 1.0), Chunk([3], "length", 2.0),
        ]), action_budget=6, seed=43)
        self.assertEqual(step["delta_generated_tokens"], 3)
        self.assertEqual(step["delta_inserted_tokens"], 2)
        self.assertEqual(step["delta_charged_tokens"], 5)
        self.assertEqual(step["traces"][0]["prefix_ids"], [1, 2, 3, 8, 3, 7])
        self.assertEqual(step["traces"][0]["generated_ids"], [3, 7, 3])
        self.assertEqual(step["traces"][0]["inserted_ids"], [8, 7])
        self.assertFalse(step["done"])
        result = run_action(backend, state, action="bf",
                            protocol={"action_budget": 6}, seed=43)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 8])
        self.assertEqual(backend.calls[2][0], [99, 1, 2, 3, 8, 3, 7])
        self.assertEqual(result["final_answer"], "42")
        self.assertEqual(result["delta_generated_tokens"], 6)
        self.assertEqual(result["delta_inserted_tokens"], 2)
        self.assertEqual(result["total_charged_tokens"], 10)
        self.assertEqual(result["remaining_tokens_before_action"], 8)
        self.assertEqual(result["remaining_tokens_after_action"], 3)
        self.assertEqual(result["remaining_tokens_after_rollout"], 0)
        self.assertEqual(sum(t["delta_charged_tokens"] for t in result["traces"]), 8)

    def test_bf_keeps_natural_close_when_wait_does_not_fit(self):
        backend = Backend([Chunk([3, 7], "think_end", 0.5)])
        result = budget_forcing_action(make_state(), backend, action_budget=4, seed=43)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["traces"][0]["prefix_ids"], [1, 2, 3, 7])

    def test_exhaustion_without_final_answer_is_terminal_abstention(self):
        state = make_state()
        state["total_budget"] = 4
        backend = Backend([Chunk([2, 3], "length", 1.0)])
        result = continue_action(state, backend, action_budget=8, seed=43)
        self.assertTrue(result["done"])
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["finish_reason"], "budget_exhausted")
        self.assertEqual(result["total_charged_tokens"], 4)
        self.assertEqual(result["remaining_tokens_after_rollout"], 0)

    def test_invalid_identity_and_eos_prefix_never_generate(self):
        state = make_state()
        state["model_name"] = "other-model"
        backend = Backend([])
        with self.assertRaisesRegex(ValueError, "model_name"):
            continue_action(state, backend, action_budget=2, seed=43)
        state["model_name"] = "test-model"
        state["prefix_ids"] = [1, 0]
        result = continue_action(state, backend, action_budget=2, seed=43)
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(result["delta_charged_tokens"], 0)
        self.assertEqual(backend.calls, [])

    def test_shared_jsonl_runner_preserves_input_and_separates_gold(self):
        state = {**make_state(), "gold_answer": "42"}
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            output = Path(tmp) / "outcomes.jsonl"
            source.write_text(json.dumps(state) + "\n")
            original = source.read_bytes()
            created = []

            def backend_factory(*args, **kwargs):
                backend = Backend([Chunk([7, 4, 5, 0], "eos", 0.5)])
                created.append(backend)
                return backend

            args = ["--states", str(source), "--output", str(output),
                    "--model-name", "test-model", "--action", "continue",
                    "--action-budget", "4", "--rollout-seeds", "43",
                    "--step-only", "--evaluate"]
            self.assertEqual(run_shared_main(args, backend_factory=backend_factory), 0)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(len(created[0].calls), 1)
            row = json.loads(output.read_text().splitlines()[0])
            self.assertNotIn("gold_answer", row)
            self.assertEqual(row["final_answer"], "42")
            self.assertEqual(row["total_charged_tokens"], 6)
            graded = json.loads(output.with_suffix(".graded.jsonl").read_text())
            self.assertEqual(graded["correct"], 1)
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertFalse(summary["is_full_problem_accuracy"])
            self.assertEqual(summary["correct_terminal_outcomes"], 1)
            with self.assertRaises(SystemExit):
                run_shared_main(args, backend_factory=backend_factory)

    def test_shared_jsonl_rejects_text_only_state_before_gpu(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            source.write_text(json.dumps({"state_id": "s", "problem_id": "p",
                                          "prompt_ids": [1], "prefix_ids": "...",
                                          "total_budget": 10, "spent_tokens": 3}) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid token state"):
                load_states(source, model_name="test-model")

    def test_separate_builder_labels_and_action_sampling(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            labels = Path(tmp) / "labels.jsonl"
            output = Path(tmp) / "outcomes.jsonl"
            state = {**make_state(), "quantization": "none",
                     "temperature": 0.6, "top_p": 0.95,
                     "top_k": 20}
            state.pop("gold_answer")
            source.write_text(json.dumps(state) + "\n")
            labels.write_text(json.dumps({"state_id": "s001", "gold_answer": "42"}) + "\n")
            created = []

            def backend_factory(*args, **kwargs):
                backend = Backend([Chunk([7, 4, 5, 0], "eos", 0.5)])
                created.append(backend)
                return backend

            args = ["--states", str(source), "--labels", str(labels),
                    "--output", str(output), "--model-name", "test-model",
                    "--action", "continue", "--action-budget", "4",
                    "--rollout-seeds", "43", "--step-only", "--evaluate"]
            self.assertEqual(run_shared_main(args, backend_factory=backend_factory), 0)
            self.assertEqual(created[0].calls[0][4],
                             {"temperature": 0.7, "top_p": 0.9, "top_k": 20})
            graded = json.loads(output.with_suffix(".graded.jsonl").read_text())
            self.assertEqual(graded["correct"], 1)
            self.assertNotIn("gold_answer", json.loads(output.read_text()))

    def test_shared_state_rejects_different_quantization(self):
        state = {**make_state(), "quantization": "none"}
        backend = Backend([])
        backend.quantization = "bnb4"
        with self.assertRaisesRegex(ValueError, "quantization"):
            continue_action(state, backend, action_budget=2, seed=43)

    def test_identity_failure_does_not_create_result_files(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            output = Path(tmp) / "outcomes.jsonl"
            state = {**make_state(), "quantization": "none"}
            state.pop("gold_answer")
            source.write_text(json.dumps(state) + "\n")

            def backend_factory(*args, **kwargs):
                backend = Backend([])
                backend.quantization = "bnb4"
                return backend

            args = ["--states", str(source), "--output", str(output),
                    "--model-name", "test-model", "--action", "continue"]
            with self.assertRaisesRegex(ValueError, "quantization"):
                run_shared_main(args, backend_factory=backend_factory)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".manifest.json").exists())

    def test_remaining_budget_is_checked_and_action_is_capped(self):
        state = {**make_state(), "total_budget": 5, "spent_tokens": 4,
                 "remaining_tokens": 1}
        backend = Backend([Chunk([3], "length", 0.1)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 512, "finish": False}, seed=43)
        self.assertEqual(backend.calls[0][1], 1)
        self.assertEqual(result["allocated_action_budget"], 1)
        self.assertEqual(result["total_charged_tokens"], 5)
        self.assertEqual(result["remaining_tokens_after_action"], 0)
        state["remaining_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "remaining_tokens"):
            continue_action(state, Backend([]), action_budget=1, seed=43)


if __name__ == "__main__":
    unittest.main()
