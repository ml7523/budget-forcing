"""Shared state/outcome contract for Continue and Budget Forcing."""

import copy
import json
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


def policy_result(spent, *, generated=1, inserted=0, answer="42", reason="eos"):
    """Test double: no production prompt or actual generation is supplied here."""
    charged = generated + inserted
    return dict(done=True, final_answer=answer, finish_reason=reason,
                delta_generated_tokens=generated, delta_inserted_tokens=inserted,
                delta_charged_tokens=charged, total_charged_tokens=spent + charged,
                latency_sec=0.1)


class ControllerActionTests(unittest.TestCase):
    def test_natural_action_hands_exact_state_and_original_backend_to_policy(self):
        state = {**make_state(), "spent_tokens": 1024, "total_budget": 4096}
        original = copy.deepcopy(state)
        backend = Backend([Chunk([3] * 512, "length", 1.0)])

        def policy(after, shared_backend, **options):
            self.assertIs(shared_backend, backend)
            self.assertEqual(after["prompt_ids"], [99])
            self.assertEqual(after["prefix_ids"], [1, 2] + [3] * 512)
            self.assertEqual(after["spent_tokens"], 1536)
            self.assertNotIn("gold_answer", after)
            self.assertEqual(options, dict(remaining_budget=2560, seed=43,
                                          temperature=0.7, top_p=0.9, top_k=20))
            after["prefix_ids"].clear()  # Policy input is a private copy.
            return policy_result(1536, generated=8, inserted=2)

        result = continue_action(state, backend, action_budget=512, common_policy=policy)
        self.assertEqual(state, original)
        self.assertEqual(backend.calls[0][1:4], (512, 43, False))
        self.assertNotIn("suppress_tokens", backend.calls[0][4])
        self.assertEqual(result["final_answer"], "42")
        self.assertTrue(result["done"])
        self.assertIsNone(result["next_state"])
        self.assertEqual(result["intermediate"]["prefix_ids"], [1, 2] + [3] * 512)
        self.assertEqual(result["action_charged_tokens"], 512)
        self.assertEqual(result["finish_charged_tokens"], 10)
        self.assertEqual(result["delta_charged_tokens"], 522)
        self.assertEqual(result["total_charged_tokens"], 1546)
        self.assertEqual(result["remaining_tokens_after_action"], 2560)
        self.assertEqual(result["remaining_tokens_after_rollout"], 2550)
        self.assertEqual(sum(t["delta_charged_tokens"] for t in result["traces"]), 522)

    def test_early_eos_is_allowed_and_skips_common_policy(self):
        backend = Backend([Chunk([7, 4, 5, 0], "eos", 0.1)])
        policy = Mock(side_effect=AssertionError("Repeated an ended generation"))
        result = continue_action(make_state(), backend, action_budget=8, common_policy=policy)
        self.assertEqual(result["delta_generated_tokens"], 4)
        self.assertEqual(result["final_answer"], "42")
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["raw_answer_text"], "Final answer: 42<|im_end|>")
        self.assertEqual(result["remaining_tokens_after_action"], 4)
        self.assertTrue(result["done"])
        self.assertIsNone(result["next_state"])
        policy.assert_not_called()

    def test_thinking_end_does_not_stop_natural_action_or_prevent_policy(self):
        backend = Backend([Chunk([7, 4, 5], "length", 0)])
        policy = Mock(return_value=policy_result(5, generated=1, answer="43"))
        result = continue_action(make_state(), backend, action_budget=3, common_policy=policy)
        self.assertEqual(result["final_answer"], "43")  # Common policy owns final answer.
        self.assertEqual(policy.call_args.args[0]["prefix_ids"], [1, 2, 7, 4, 5])
        self.assertTrue(policy.call_args.args[0]["has_thinking_end"])
        self.assertFalse(backend.calls[0][3])

    def test_closed_thinking_prefix_can_continue_into_answer(self):
        state = {**make_state(), "prefix_ids": [1, 7], "has_thinking_end": True}
        result = continue_action(state, Backend([Chunk([4, 5, 0], "eos", 0)]),
                                 action_budget=8, finish=False)
        self.assertEqual(result["final_answer"], "42")

    def test_no_policy_fails_before_generating_in_default_full_mode(self):
        for action in (continue_action, budget_forcing_action):
            backend = Backend([])
            with self.subTest(action=action.__name__), self.assertRaisesRegex(ValueError, "common_policy"):
                action(make_state(), backend, action_budget=2)
            self.assertEqual(backend.calls, [])

    def test_single_step_returns_reusable_state_without_policy(self):
        state = make_state()
        original = copy.deepcopy(state)
        backend = Backend([Chunk([3, 3], "length", 0), Chunk([3], "length", 0)])
        step = run_action(backend, state, action="continue",
                          protocol={"action_budget": 2, "finish": False, "finish_reserve": 512})
        self.assertFalse(step["done"])
        self.assertEqual(step["finish"], "step_only")
        next_state = step["next_state"]
        self.assertEqual(next_state["spent_tokens"], 4)
        self.assertEqual(next_state["remaining_tokens"], 6)
        self.assertEqual(next_state["parent_state_id"], "s001")
        self.assertNotIn("gold_answer", next_state)
        second = run_action(next_state, backend, action="continue", action_budget=1,
                            seed=44, finish=False)
        self.assertEqual(second["total_charged_tokens"], 5)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 3])
        self.assertEqual(state, original)

    def test_rejects_short_length_chunk_but_not_early_eos(self):
        with self.assertRaisesRegex(ValueError, "requested cap"):
            continue_action(make_state(), Backend([Chunk([3], "length", 0)]),
                            action_budget=2, finish=False)

    def test_action_uses_remaining_budget_without_reserve(self):
        backend = Backend([Chunk([3] * 4, "length", 0)])
        state = {**make_state(), "spent_tokens": 4, "total_budget": 8, "remaining_tokens": 4}
        policy = Mock(side_effect=AssertionError("No remaining budget"))
        result = continue_action(state, backend, action_budget=512, common_policy=policy)
        self.assertEqual(backend.calls[0][1], 4)
        self.assertEqual(result["total_charged_tokens"], 8)
        self.assertTrue(result["done"])
        self.assertEqual(result["finish_reason"], "budget_exhausted")
        self.assertIsNone(result["final_answer"])
        policy.assert_not_called()

    def test_one_token_remainder_is_passed_to_policy(self):
        backend = Backend([Chunk([3, 3], "length", 0)])
        policy = Mock(return_value=policy_result(4, generated=1, answer=None,
                                                reason="budget_exhausted"))
        result = continue_action({**make_state(), "total_budget": 5}, backend,
                                 action_budget=2, common_policy=policy)
        self.assertEqual(policy.call_args.kwargs["remaining_budget"], 1)
        self.assertEqual(result["total_charged_tokens"], 5)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["delta_inserted_tokens"], 0)

    def test_zero_balance_and_eos_prefix_do_not_generate(self):
        for state in ({**make_state(), "total_budget": 2},
                      {**make_state(), "prefix_ids": [1, 0]}):
            for action in (continue_action, budget_forcing_action):
                with self.subTest(state=state, action=action.__name__):
                    backend = Backend([])
                    result = action(state, backend, action_budget=2)
                    self.assertTrue(result["done"])
                    self.assertEqual(result["status"], "infeasible")
                    self.assertEqual(result["delta_charged_tokens"], 0)
                    self.assertEqual(backend.calls, [])

    def test_provenance_and_remaining_balance_are_validated_before_generation(self):
        for key, value in (("model_name", "other"), ("quantization", "bnb4"),
                           ("remaining_tokens", 3), ("has_thinking_end", True)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                continue_action({**make_state(), key: value}, Backend([]), action_budget=1,
                                finish=False)

    def test_flat_sampling_overrides_protocol_and_passes_to_policy(self):
        backend = Backend([Chunk([3], "length", 0)])
        protocol = {"temperature": 0.8, "top_p": 0.9, "top_k": 10}
        original = dict(protocol)
        policy = Mock(return_value=policy_result(3))
        continue_action(make_state(), backend, action_budget=1, seed=44,
                        temperature=0.6, top_p=0.95, top_k=20,
                        protocol=protocol, common_policy=policy)
        self.assertEqual(protocol, original)
        self.assertEqual(backend.calls[0][4], {"temperature": 0.6, "top_p": 0.95, "top_k": 20})
        self.assertEqual(policy.call_args.kwargs["seed"], 44)
        self.assertEqual(policy.call_args.kwargs["temperature"], 0.6)

    def test_bf_rejected_tokens_remain_charged_when_common_policy_takes_over(self):
        backend = Backend([Chunk([3, 7], "think_end", 1), Chunk([3], "length", 2)])
        policy = Mock(return_value=policy_result(7, generated=2, inserted=1))
        result = budget_forcing_action(make_state(), backend, action_budget=6,
                                       common_policy=policy)
        after = policy.call_args.args[0]
        self.assertEqual(after["prefix_ids"], [1, 2, 3, 8, 3, 7])
        self.assertEqual(after["spent_tokens"], 7)  # Retained prefix len is only 6.
        self.assertEqual(policy.call_args.kwargs["remaining_budget"], 3)
        self.assertEqual(result["final_answer"], "42")
        self.assertEqual(result["total_charged_tokens"], 10)
        self.assertEqual(result["delta_generated_tokens"], 5)
        self.assertEqual(result["delta_inserted_tokens"], 3)
        self.assertEqual(result["traces"][0]["generated_ids"], [3, 7, 3])
        self.assertEqual(sum(t["delta_charged_tokens"] for t in result["traces"]), 8)

    def test_bf_step_only_keeps_natural_close_when_wait_cannot_fit(self):
        result = budget_forcing_action(make_state(), Backend([Chunk([3, 7], "think_end", 0)]),
                                       action_budget=4, finish=False)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["traces"][0]["prefix_ids"], [1, 2, 3, 7])

    def test_bf_candidate_without_eos_still_runs_common_policy(self):
        state = {**make_state(), "prefix_ids": [1, 7], "has_thinking_end": True}
        policy = Mock(return_value=policy_result(4, answer="43"))
        result = budget_forcing_action(state, Backend([Chunk([4, 5], "length", 0)]),
                                       action_budget=2, common_policy=policy)
        self.assertEqual(result["final_answer"], "43")
        policy.assert_called_once()

    def test_bf_eos_without_answer_is_terminal_without_second_call(self):
        state = {**make_state(), "prefix_ids": [1, 7], "has_thinking_end": True}
        for finish in (False, True):
            with self.subTest(finish=finish):
                policy = Mock(side_effect=AssertionError("Ended prefix"))
                result = budget_forcing_action(state, Backend([Chunk([3, 0], "eos", 0)]),
                                               action_budget=3, common_policy=policy, finish=finish)
                self.assertTrue(result["done"])
                self.assertIsNone(result["final_answer"])
                self.assertIsNone(result["next_state"])
                policy.assert_not_called()

    def test_cli_full_mode_requires_policy_before_model_load(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "states.jsonl", root / "outcomes.jsonl"
            source.write_text(json.dumps(make_state()) + "\n")
            with self.assertRaises(SystemExit):
                run_shared_main(self.cli_args(source, output),
                                backend_factory=lambda *a, **kw: self.fail("Loaded model"))
            self.assertFalse(output.exists())

    @staticmethod
    def cli_args(source, output):
        return ["--states", str(source), "--output", str(output),
                "--model-name", "test-model", "--action", "continue",
                "--action-budget", "2", "--rollout-seeds", "43"]

    def test_cli_step_only_is_explicit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "states.jsonl", root / "outcomes.jsonl"
            source.write_text(json.dumps(make_state()) + "\n")
            backend = Backend([Chunk([3, 3], "length", 0)])
            run_shared_main(self.cli_args(source, output) + ["--step-only"],
                            backend_factory=lambda *a, **kw: backend)
            result = json.loads(output.read_text())
            self.assertFalse(result["done"])
            self.assertEqual(result["finish"], "step_only")
            self.assertEqual(result["delta_charged_tokens"], 2)

    def test_cli_loads_policy_and_grades_only_its_final_answer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output, labels = (root / name for name in
                                      ("states.jsonl", "outcomes.jsonl", "labels.jsonl"))
            source.write_text(json.dumps(make_state()) + "\n")
            original = source.read_bytes()
            labels.write_text(json.dumps({"state_id": "s001", "gold_answer": "42"}) + "\n")
            backend = Backend([Chunk([3, 3], "length", 0), Chunk([3, 3], "length", 0)])

            def finish(after, model, **options):
                return policy_result(after["spent_tokens"], answer="42" if options["seed"] == 43 else None)

            with patch.dict(sys.modules, {"test_inki_policy": SimpleNamespace(finish=finish)}):
                run_shared_main(self.cli_args(source, output) + [
                    "--rollout-seeds", "43", "44", "--evaluate", "--labels", str(labels),
                    "--common-policy", "test_inki_policy:finish"],
                    backend_factory=lambda *a, **kw: backend)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            grades = [json.loads(line) for line in output.with_suffix(".graded.jsonl").read_text().splitlines()]
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual([g["outcome_id"] for g in grades], [r["outcome_id"] for r in rows])
            self.assertEqual([g["correct"] for g in grades], [1, 0])
            self.assertEqual([r["finish"] for r in rows], ["common_policy", "common_policy"])
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(summary["accuracy"], 0.5)
            self.assertEqual(summary["answer_coverage"], 0.5)
            manifest = json.loads(output.with_suffix(".manifest.json").read_text())
            self.assertEqual(manifest["protocol"]["suppressed_token_ids"], [])
            self.assertEqual(manifest["protocol"]["finish_mode"], "common_policy")
            self.assertNotIn("force_token_ids", manifest["protocol"])
            self.assertEqual(manifest["config"]["common_policy"], "test_inki_policy:finish")
            self.assertIn("sllm_exp/common_policy.py", manifest["code_sha256"])

    def test_shared_jsonl_rejects_text_only_state_before_gpu(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "states.jsonl"
            source.write_text(json.dumps({**make_state(), "prefix_ids": "..."}) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid token state"):
                load_states(source, model_name="test-model")

    def test_identity_failure_does_not_create_result_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "states.jsonl", root / "outcomes.jsonl"
            source.write_text(json.dumps({**make_state(), "quantization": "none"}) + "\n")
            backend = Backend([])
            backend.quantization = "bnb4"
            with self.assertRaisesRegex(ValueError, "quantization"):
                run_shared_main(self.cli_args(source, output) + ["--step-only"],
                                backend_factory=lambda *a, **kw: backend)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".manifest.json").exists())

    def test_continue_evaluate_requires_separate_labels_before_gpu(self):
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "states.jsonl", Path(tmp) / "outcomes.jsonl"
            source.write_text(json.dumps(make_state()) + "\n")
            with self.assertRaises(SystemExit):
                run_shared_main(self.cli_args(source, output) + ["--evaluate", "--step-only"],
                                backend_factory=lambda *a, **kw: self.fail("Loaded model"))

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



if __name__ == "__main__":
    unittest.main()
