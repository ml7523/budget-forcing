"""Branch and Continue can use one loaded model without a second model load."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from sllm_exp.backend import Chunk, HFBackend
from sllm_exp.controller_actions import continue_action
from sllm_exp.scoring import load_shared_scorer, resolve_sc_repo


def source_backend():
    pieces = {0: "<|im_end|>", 1: "<think>", 2: "reason", 3: "more",
              4: "Final answer: ", 5: "42", 7: "</think>", 9: "\n\n"}
    encode = {"<think>": [1], "</think>": [7], "</think>\n\n": [7, 9]}
    tokenizer = SimpleNamespace(
        encode=lambda text, **kw: encode[text], eos_token_id=0,
        decode=lambda ids, skip_special_tokens=False: "".join(
            pieces.get(token, "?") for token in ids
            if not skip_special_tokens or token != 0),
    )
    return SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(),
                              generation_config=SimpleNamespace(eos_token_id=0)),
        tokenizer=tokenizer, model_name="test-model", enable_thinking=True,
        model_revision=lambda: "a" * 40,
        tokenizer_fingerprint=lambda: "tokenizer", generation_signature=lambda: "signature",
    )


def state():
    return {"state_id": "s001", "problem_id": "p001", "prompt_ids": [99],
            "prefix_ids": [1, 2], "spent_tokens": 2, "total_budget": 10,
            "question": "What is 6 times 7?", "model_name": "test-model",
            "enable_thinking": True, "quantization": "none",
            "model_revision": "a" * 40, "tokenizer_fingerprint": "tokenizer",
            "generation_signature": "signature"}


class SharedBackendTests(unittest.TestCase):
    def test_adapter_shares_objects_and_provenance_without_running_constructor(self):
        source = source_backend()
        with patch.object(HFBackend, "__init__", side_effect=AssertionError("Model reloaded")):
            adapted = HFBackend.from_backend(source)
        self.assertIs(adapted.model, source.model)
        self.assertIs(adapted.tokenizer, source.tokenizer)
        self.assertIs(HFBackend.from_backend(adapted), adapted)
        self.assertEqual(adapted.model_revision(), source.model_revision())
        self.assertEqual(adapted.tokenizer_fingerprint(), source.tokenizer_fingerprint())
        self.assertEqual(adapted.generation_signature(), source.generation_signature())
        self.assertEqual(adapted.eos_ids, {0})
        source.model.generation_config.eos_token_id = None
        self.assertEqual(HFBackend.from_backend(source).eos_ids, {0})

    def test_real_branch_and_continue_entrypoints_use_the_same_loaded_model(self):
        load_shared_scorer(resolve_sc_repo())
        from src.methods.controller_branch import branch_action

        source = source_backend()
        original = state()
        untouched = copy.deepcopy(original)

        def continuation(reasoning_state, num_samples, max_new_tokens, seed):
            self.assertEqual(num_samples, 2)
            self.assertEqual(max_new_tokens, 4)
            generated = [[7, 4, 5, 0] for _ in range(num_samples)]
            full = [list(reasoning_state.prefix_token_ids) + ids for ids in generated]
            return {"responses": [source.tokenizer.decode(ids, skip_special_tokens=True) for ids in full],
                    "raw_responses": [source.tokenizer.decode(ids) for ids in full],
                    "generated_tokens": [4, 4], "generated_token_ids": generated,
                    "response_token_ids": full, "finish_reasons": ["eos", "eos"],
                    "has_thinking_end": [True, True], "latency": 0.1, "input_tokens": 3}

        source.continue_from_state = Mock(side_effect=continuation)
        with patch.object(HFBackend, "__init__", side_effect=AssertionError("Model reloaded")):
            with patch.object(HFBackend, "generate", autospec=True,
                              return_value=Chunk([3, 3], "length", 0.1)) as generate:
                continued = continue_action(original, source, action_budget=2, seed=43,
                                            temperature=0.6, top_p=0.95, top_k=20, finish=False)
            branched = branch_action(original, source, action_budget=8, seed=43,
                                     temperature=0.6, top_p=0.95, top_k=20)
        adapted = generate.call_args.args[0]
        self.assertIs(adapted.model, source.model)
        self.assertIs(adapted.tokenizer, source.tokenizer)
        self.assertEqual(generate.call_args.args[1], [99, 1, 2])
        self.assertEqual(continued["delta_charged_tokens"], 2)
        self.assertEqual(branched["delta_charged_tokens"], 8)
        self.assertEqual(branched["final_answer"], "42")
        self.assertEqual(original, untouched)
        self.assertFalse(hasattr(source, "generate"))

    def test_common_policy_receives_original_backend_without_model_reload(self):
        source = source_backend()

        def policy(after, backend, **options):
            self.assertIs(backend, source)
            self.assertIs(backend.model, source.model)
            self.assertEqual(after["prefix_ids"], [1, 2, 3])
            self.assertEqual(options["remaining_budget"], 7)
            return dict(done=True, final_answer="42", finish_reason="eos",
                        delta_generated_tokens=1, delta_inserted_tokens=0,
                        delta_charged_tokens=1, total_charged_tokens=4, latency_sec=0.1)

        with patch.object(HFBackend, "__init__", side_effect=AssertionError("Model reloaded")):
            with patch.object(HFBackend, "generate", return_value=Chunk([3], "length", 0.1)):
                result = continue_action(state(), source, action_budget=1, common_policy=policy)
        self.assertEqual(result["final_answer"], "42")

    def test_adaptation_does_not_bypass_identity_checks(self):
        source = source_backend()
        invalid = {**state(), "model_revision": "b" * 40}
        with patch.object(HFBackend, "generate", side_effect=AssertionError("Generated before validation")):
            with self.assertRaisesRegex(ValueError, "model_revision"):
                continue_action(invalid, source, action_budget=2)

    def test_adapter_rejects_undeclared_quantization_and_non_qwen_delimiters(self):
        source = source_backend()
        source.model.is_quantized = True
        with self.assertRaisesRegex(ValueError, "quantization"):
            HFBackend.from_backend(source)
        source.model.is_quantized = False
        source.tokenizer.encode = lambda *a, **kw: [1, 2]
        with self.assertRaisesRegex(ValueError, "single-token"):
            HFBackend.from_backend(source)

    def test_revision_fallback_only_accepts_an_explicit_commit(self):
        backend = HFBackend.__new__(HFBackend)
        backend.model = SimpleNamespace(config=SimpleNamespace())
        backend.requested_revision = "a" * 40
        self.assertEqual(backend.model_revision(), "a" * 40)
        backend.requested_revision = "main"
        self.assertIsNone(backend.model_revision())


if __name__ == "__main__":
    unittest.main()
