"""Continue must produce a full state that a later action can consume."""

import copy
import unittest

from sllm_exp.backend import Chunk
from sllm_exp.controller_actions import _state
from sllm_exp.team_actions import (ActionProtocol, run_action,
                                   run_continue_step, run_natural_continue)


class Backend:
    think_end_id = 7
    eos_ids = {0}

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def decode(self, ids):
        return "".join({0: "<|im_end|>", 2: "reason", 3: "more",
                        4: "Final answer: ", 5: "42", 7: "</think>"}.get(t, "")
                       for t in ids)

    def decode_clean(self, ids):
        return self.decode(ids).replace("<|im_end|>", "")

    def encode(self, text):
        return {"</think>\n\n": [7, 9]}[text]

    def generate(self, context, limit, seed, stop_on_think_end=False, **sampling):
        self.calls.append((list(context), limit, seed, stop_on_think_end, sampling))
        chunk = self.chunks.pop(0)
        assert len(chunk.ids) <= limit
        return chunk


def state(total=20, spent=2):
    return {"state_id": "s001", "problem_id": "math_123", "prompt_ids": [99],
            "prefix_ids": [1, 2], "total_budget": total, "spent_tokens": spent,
            "question": "6 times 7?"}


class ContinueTransitionTests(unittest.TestCase):
    def test_no_controller_stops_at_natural_eos_and_leaves_unused_budget(self):
        backend = Backend([Chunk([3, 7, 4, 5, 0], "eos", 0)])
        result = run_natural_continue(backend, state(total=10), "continue",
                                      ActionProtocol(delta=1, finish_reserve=4), 43)
        self.assertEqual(backend.calls[0][1], 8)  # B-C, not delta or reserve
        self.assertFalse(backend.calls[0][3])
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["finish_reason"], "natural_eos")
        self.assertEqual(result["delta_generated_tokens"], 5)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["remaining_tokens_after_action"], 3)

    def test_no_controller_abstains_at_total_budget_without_eos(self):
        backend = Backend([Chunk([3, 3, 3, 3], "length", 0)])
        result = run_natural_continue(backend, state(total=6), "continue",
                                      ActionProtocol(delta=1, finish_reserve=4), 43)
        self.assertEqual(backend.calls[0][1], 4)
        self.assertTrue(result["done"])
        self.assertIsNone(result["final_text"])
        self.assertIsNone(result["next_state"])
        self.assertEqual(result["finish_reason"], "budget_exhausted")
        self.assertEqual(result["total_charged_tokens"], 6)

    def test_cutoff_returns_exact_reusable_state_and_historical_cost(self):
        source = state(spent=4)  # two discarded tokens were already charged
        original = copy.deepcopy(source)
        backend = Backend([Chunk([3, 7, 4], "length", 0)])
        result = run_continue_step(backend, source, "continue",
                                   ActionProtocol(delta=3, finish_reserve=4), 43)
        self.assertEqual(source, original)
        self.assertEqual(backend.calls[0][0], [99, 1, 2])
        self.assertEqual(backend.calls[0][1], 3)
        self.assertFalse(backend.calls[0][3])  # do not stop at </think>
        self.assertFalse(result["done"])
        self.assertIsNone(result["final_text"])
        self.assertEqual(result["finish_reason"], "action_limit")
        self.assertEqual(result["delta_generated_tokens"], 3)
        self.assertEqual(result["delta_inserted_tokens"], 0)
        next_state = result["next_state"]
        self.assertEqual(next_state["prompt_ids"], [99])
        self.assertEqual(next_state["prefix_ids"], [1, 2, 3, 7, 4])
        self.assertEqual(next_state["spent_tokens"], 7)
        self.assertEqual(next_state["remaining_tokens"], 13)
        self.assertTrue(next_state["has_thinking_end"])
        self.assertEqual(result["intermediate"]["state_id"], next_state["state_id"])
        self.assertEqual(_state(next_state, backend)[3], 7)

    def test_next_continue_resumes_from_returned_state(self):
        backend = Backend([Chunk([3], "length", 0), Chunk([7, 4, 5, 0], "eos", 0)])
        first = run_continue_step(backend, state(), "continue",
                                  ActionProtocol(delta=1, finish_reserve=4), 43)
        second = run_continue_step(backend, first["next_state"], "continue",
                                   ActionProtocol(delta=5, finish_reserve=4), 44)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3])
        self.assertTrue(second["done"])
        self.assertIsNone(second["next_state"])
        self.assertEqual(second["final_text"], "Final answer: 42")
        self.assertEqual(second["total_charged_tokens"], 7)

    def test_reserve_leaves_state_for_another_action(self):
        source = state(total=5, spent=2)
        backend = Backend([])
        result = run_continue_step(backend, source, "continue",
                                   ActionProtocol(finish_reserve=4), 43)
        self.assertEqual(result["status"], "infeasible")
        self.assertFalse(result["done"])
        self.assertEqual(result["next_state"]["prefix_ids"], source["prefix_ids"])
        self.assertEqual(result["next_state"]["state_id"], source["state_id"])
        self.assertEqual(backend.calls, [])

    def test_gold_and_bf_are_not_actions_here(self):
        backend = Backend([])
        with self.assertRaisesRegex(ValueError, "gold"):
            run_continue_step(backend, {**state(), "gold_answer": "42"}, "continue",
                              ActionProtocol(), 43)
        with self.assertRaisesRegex(ValueError, "only the continue"):
            run_action(backend, state(), "budget_forcing", ActionProtocol(), 43)

    def test_terminal_answer_now_uses_common_forced_finish(self):
        backend = Backend([Chunk([3], "length", 0), Chunk([4, 5, 0], "eos", 0)])
        result = run_action(backend, state(), "continue",
                            ActionProtocol(delta=2, finish_reserve=4), 43)
        self.assertTrue(result["done"])
        self.assertEqual(result["format"], "chen-outcome-v1")
        self.assertEqual(result["finish"], "answer_now")
        self.assertFalse(backend.calls[0][3])
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 7, 9])
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["finish_reason"], "forced_answer")
        self.assertEqual(result["delta_generated_tokens"], 4)
        self.assertEqual(result["delta_inserted_tokens"], 2)
        self.assertEqual(result["total_charged_tokens"], 8)
        self.assertNotIn("next_state", result)

    def test_terminal_preserves_answer_started_inside_action(self):
        backend = Backend([Chunk([3, 7, 4], "length", 0),
                           Chunk([5, 0], "eos", 0)])
        result = run_action(backend, state(), "continue",
                            ActionProtocol(delta=3, finish_reserve=4), 43)
        self.assertFalse(backend.calls[0][3])
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 7, 4])
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["finish_reason"], "natural_answer")

    def test_terminal_natural_eos_needs_no_extra_finish(self):
        backend = Backend([Chunk([3, 7, 4, 5, 0], "eos", 0)])
        result = run_action(backend, state(), "continue",
                            ActionProtocol(delta=6, finish_reserve=4), 43)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(result["final_text"], "Final answer: 42")
        self.assertEqual(result["finish_reason"], "natural_answer")
        self.assertEqual(result["delta_inserted_tokens"], 0)

    def test_terminal_natural_close_and_think_to_budget(self):
        backend = Backend([Chunk([3], "length", 0), Chunk([3, 7], "think_end", 0),
                           Chunk([4, 0], "eos", 0)])
        result = run_action(backend, state(total=12), "continue",
                            ActionProtocol(delta=1, finish_reserve=4), 43,
                            finish="think_to_budget")
        self.assertEqual(backend.calls[1][1], 5)
        self.assertEqual(backend.calls[2][0], [99, 1, 2, 3, 3, 7])
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["finish_reason"], "natural_answer")
        self.assertEqual(result["intermediate"]["spent_tokens"], 3)
        self.assertLessEqual(result["total_charged_tokens"], 12)

    def test_default_protocol_hash_matches_ar(self):
        self.assertEqual(ActionProtocol().hash(), "03db5b6f328d4554")


if __name__ == "__main__":
    unittest.main()
