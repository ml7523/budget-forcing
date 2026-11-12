"""Shared state/outcome contract for Continue and Budget Forcing."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from sllm_exp.backend import Chunk, HFBackend
from sllm_exp.controller_actions import (budget_forcing_action, continue_action,
                                         run_action)
from sllm_exp.run_shared_states import load_states, main as run_shared_main
from sllm_exp.scoring import resolve_sc_repo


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
        return {" Wait": [8], "</think>\n\n": [7, 9]}[text]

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
    def test_continue_then_answer_now_preserves_history_and_charges_each_phase(self):
        state = {**make_state(), "spent_tokens": 4, "total_budget": 14}
        original = copy.deepcopy(state)
        backend = Backend([Chunk([3, 3], "length", 1.0),
                           Chunk([4, 5, 0], "eos", 2.0)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 2, "finish_reserve": 5,
                                      "answer_max_tokens": 3}, seed=43)
        self.assertEqual(state, original)
        self.assertEqual(backend.calls[0][:4], ([99, 1, 2], 2, 43, False))
        self.assertEqual(backend.calls[0][4]["suppress_tokens"], (0, 7))
        self.assertEqual(backend.calls[1][:4], ([99, 1, 2, 3, 3, 7, 9], 3, 100043, False))
        self.assertNotIn("suppress_tokens", backend.calls[1][4])
        self.assertEqual(result["final_answer"], "42")
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["raw_answer_text"], "Final answer: 42<|im_end|>")
        self.assertTrue(result["done"])
        self.assertTrue(result["answer_extracted"])
        self.assertEqual(result["answer_generation_reason"], "eos")
        self.assertEqual(result["delta_generated_tokens"], 5)
        self.assertEqual(result["delta_inserted_tokens"], 2)
        self.assertEqual(result["action_charged_tokens"], 2)
        self.assertEqual(result["finish_charged_tokens"], 5)
        self.assertEqual(result["total_charged_tokens"], 11)
        self.assertEqual(result["remaining_tokens_after_action"], 8)
        self.assertEqual(result["remaining_tokens_after_rollout"], 3)
        self.assertEqual([t["phase"] for t in result["traces"]], ["action", "forced_insert", "answer"])
        self.assertEqual(sum(len(t["token_ids"]) for t in result["traces"]), 7)

    def test_continue_single_step_returns_reusable_state(self):
        state = make_state()
        protocol = {"action_budget": 2, "finish_reserve": 3, "finish": False}
        backend = Backend([Chunk([3, 3], "length", 1.0), Chunk([3, 3], "length", 1.0)])
        result = run_action(backend, state, action="continue", protocol=protocol, seed=43)
        self.assertFalse(result["done"])
        self.assertEqual(result["finish"], "step_only")
        self.assertEqual(result["finish_reason"], "action_step_complete")
        intermediate = result["intermediate"]
        self.assertEqual(intermediate["prefix_ids"], [1, 2, 3, 3])
        self.assertEqual(intermediate["prompt_ids"], state["prompt_ids"])
        self.assertEqual(intermediate["parent_state_id"], state["state_id"])
        self.assertNotEqual(intermediate["state_id"], state["state_id"])
        self.assertEqual(intermediate["tokenizer_fingerprint"], state["tokenizer_fingerprint"])
        self.assertEqual(intermediate["spent_tokens"], 4)
        self.assertEqual(intermediate["remaining_tokens"], 6)
        self.assertNotIn("gold_answer", intermediate)
        second = run_action(backend, intermediate, action="continue", protocol=protocol, seed=44)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 3])
        self.assertEqual(second["intermediate"]["spent_tokens"], 6)

    def test_continue_uses_bowen_default_reserve_and_answer_cap(self):
        for budget, action_limit, answer_limit in ((614, 100, 510), (2000, 512, 1024)):
            with self.subTest(budget=budget):
                state = {**make_state(), "total_budget": budget}
                backend = Backend([Chunk([3] * action_limit, "length", 0),
                                   Chunk([4, 5, 0], "eos", 0)])
                result = run_action(backend, state, action="continue",
                                    protocol={"action_budget": 512}, seed=43)
                self.assertEqual([call[1] for call in backend.calls], [action_limit, answer_limit])
                self.assertEqual(result["total_charged_tokens"], 2 + action_limit + 2 + 3)

    def test_continue_rejects_early_termination_from_backend(self):
        for chunk in (Chunk([7, 3], "length", 0), Chunk([3, 0], "eos", 0),
                      Chunk([3], "length", 0)):
            with self.subTest(chunk=chunk), self.assertRaisesRegex(ValueError, "fill the action budget"):
                continue_action(make_state(), Backend([chunk]), action_budget=2, seed=43,
                                protocol={"finish_reserve": 3})

    def test_hf_forwards_suppression_only_for_the_requested_generation(self):
        torch = Mock(cuda=Mock(), inference_mode=MagicMock())
        transformers = SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list,
                                       set_seed=Mock())
        output = MagicMock()
        output.__getitem__.return_value.tolist.return_value = [3]
        backend = HFBackend.__new__(HFBackend)
        backend.think_end_id = 7
        backend.eos_ids = {0}
        backend.tokenizer = SimpleNamespace(pad_token_id=0)
        backend.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=100),
            generation_config=SimpleNamespace(suppress_tokens=[8]),
            device="fake", generate=Mock(return_value=output),
        )
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            backend.generate([99], 1, 43, suppress_tokens=(0, 7))
            backend.generate([99], 1, 44)
        action_call, answer_call = backend.model.generate.call_args_list
        self.assertEqual(action_call.kwargs["suppress_tokens"], [0, 7, 8])
        self.assertNotIn("suppress_tokens", answer_call.kwargs)
        self.assertEqual(backend.model.generation_config.suppress_tokens, [8])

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

    def test_finished_generation_can_abstain_at_global_budget(self):
        state = make_state()
        backend = Backend([Chunk([3] * 5, "length", 0), Chunk([3], "length", 0)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 8, "finish_reserve": 3}, seed=43)
        self.assertTrue(result["done"])
        self.assertFalse(result["answer_extracted"])
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["final_text"], "more")
        self.assertEqual(result["finish_reason"], "forced_answer_truncated")
        self.assertEqual(result["total_charged_tokens"], 10)
        self.assertEqual(result["remaining_tokens_after_rollout"], 0)

    def test_continue_infeasible_with_closed_prefix_or_insufficient_budget(self):
        backend = Backend([])
        cases = [
            ({**make_state(), "total_budget": 5}, "insufficient_budget"),
            ({**make_state(), "prefix_ids": [1, 7], "has_thinking_end": True},
             "prefix_already_ended"),
        ]
        for state, reason in cases:
            with self.subTest(reason=reason):
                outcome = continue_action(state, backend, action_budget=2, seed=43,
                                          protocol={"finish_reserve": 3})
                self.assertEqual(outcome["status"], "infeasible")
                self.assertEqual(outcome["finish_reason"], reason)
                self.assertIsNone(outcome["intermediate"])
                self.assertEqual(outcome["delta_charged_tokens"], 0)
        self.assertEqual(backend.calls, [])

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

    def test_shared_jsonl_runner_requires_separate_labels(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            output = Path(tmp) / "outcomes.jsonl"
            source.write_text(json.dumps({**make_state(), "gold_answer": "42"}) + "\n")
            args = ["--states", str(source), "--output", str(output),
                    "--model-name", "test-model", "--action", "continue", "--evaluate"]
            with self.assertRaises(SystemExit):
                run_shared_main(args, backend_factory=lambda *a, **kw: self.fail("Loaded model"))
            self.assertFalse(output.exists())

    def test_shared_jsonl_rejects_text_only_state_before_gpu(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            source.write_text(json.dumps({"state_id": "s", "problem_id": "p",
                                          "prompt_ids": [1], "prefix_ids": "...",
                                          "total_budget": 10, "spent_tokens": 3}) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid token state"):
                load_states(source, model_name="test-model")

    def test_continue_cli_writes_pairable_outcomes_and_grades(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, labels, output = (root / name for name in
                                      ("states.jsonl", "labels.jsonl", "outcomes.jsonl"))
            state = {**make_state(), "total_budget": 14, "quantization": "none",
                     "temperature": 0.6, "top_p": 0.95, "top_k": 20}
            state.pop("gold_answer")
            source.write_text(json.dumps(state) + "\n")
            original = source.read_bytes()
            labels.write_text(json.dumps({"state_id": "s001", "gold_answer": "42"}) + "\n")
            backend = Backend([Chunk([3] * 4, "length", 0), Chunk([4, 5, 0], "eos", 0),
                               Chunk([3] * 4, "length", 0), Chunk([3, 0], "eos", 0)])
            args = ["--states", str(source), "--labels", str(labels),
                    "--output", str(output), "--model-name", "test-model",
                    "--action", "continue", "--action-budget", "4",
                    "--finish-reserve", "4", "--rollout-seeds", "43", "44", "--evaluate"]
            self.assertEqual(run_shared_main(args, backend_factory=lambda *a, **kw: backend), 0)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(backend.calls[0][4],
                             {"temperature": 0.7, "top_p": 0.9, "top_k": 20,
                              "suppress_tokens": (0, 7)})
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            grades = [json.loads(line) for line in output.with_suffix(".graded.jsonl").read_text().splitlines()]
            self.assertEqual([g["outcome_id"] for g in grades], [r["outcome_id"] for r in rows])
            self.assertEqual([g["correct"] for g in grades], [1, 0])
            self.assertEqual([(r["state_id"], r["seed"], r["finish"]) for r in rows],
                             [("s001", 43, "answer_now"), ("s001", 44, "answer_now")])
            self.assertNotIn("gold_answer", rows[0]["intermediate"])
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(summary["answer_coverage"], 0.5)
            self.assertEqual(summary["total_action_charged_tokens"], 8)
            self.assertEqual(summary["total_finish_charged_tokens"], 9)
            manifest = json.loads(output.with_suffix(".manifest.json").read_text())
            self.assertEqual(manifest["protocol"]["force_token_ids"], [7, 9])
            self.assertEqual(manifest["protocol"]["finish_mode"], "answer_now")
            self.assertEqual(manifest["protocol"]["continue_policy"],
                             "fill_action_budget_suppress_think_end_and_eos")
            self._check_bowen_grading(root, source, rows)

    def _check_bowen_grading(self, root, source, rows):
        # Optional integration with a checkout of Bowen's reference version.
        bowen_repo = os.environ.get("BOWEN_REPO")
        if not bowen_repo:
            return
        problems = root / "problems.jsonl"
        problems.write_text(json.dumps({"uid": "math_123", "gold": "42",
                                       "question": "What is 6 times 7?"}) + "\n")
        subprocess.run(
            [sys.executable, "-m", "adaptive_restart.grade_outcomes", str(root),
             "--problems", str(problems), "--states", str(source),
             "--scorer", "team", "--sc-repo", str(resolve_sc_repo())],
            cwd=bowen_repo, check=True, capture_output=True, text=True,
        )
        grades = [json.loads(line) for line in (root / "grades.jsonl").read_text().splitlines()]
        self.assertEqual([g["outcome_id"] for g in grades], [r["outcome_id"] for r in rows])
        self.assertEqual([g["correct"] for g in grades], [True, False])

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
        state = {**make_state(), "total_budget": 8, "spent_tokens": 4,
                 "remaining_tokens": 4}
        backend = Backend([Chunk([3], "length", 0.1)])
        result = run_action(backend, state, action="continue",
                            protocol={"action_budget": 512, "finish_reserve": 3, "finish": False}, seed=43)
        self.assertEqual(backend.calls[0][1], 1)
        self.assertEqual(result["allocated_action_budget"], 1)
        self.assertEqual(result["total_charged_tokens"], 5)
        self.assertEqual(result["remaining_tokens_after_action"], 3)
        state["remaining_tokens"] = 2
        with self.assertRaisesRegex(ValueError, "remaining_tokens"):
            continue_action(state, Backend([]), action_budget=1, seed=43)


if __name__ == "__main__":
    unittest.main()
