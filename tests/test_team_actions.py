"""Continue must produce a full state that a later action can consume."""

import copy
import unittest

from sllm_exp.backend import Chunk
from sllm_exp.controller_actions import _state
from sllm_exp.team_actions import ActionProtocol, run_action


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
    def test_cutoff_returns_exact_reusable_state_and_historical_cost(self):
        source = state(spent=4)  # two discarded tokens were already charged
        original = copy.deepcopy(source)
        backend = Backend([Chunk([3, 7, 4], "length", 0)])
        result = run_action(backend, source, "continue",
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
        first = run_action(backend, state(), "continue",
                           ActionProtocol(delta=1, finish_reserve=4), 43)
        second = run_action(backend, first["next_state"], "continue",
                            ActionProtocol(delta=5, finish_reserve=4), 44)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3])
        self.assertTrue(second["done"])
        self.assertIsNone(second["next_state"])
        self.assertEqual(second["final_text"], "Final answer: 42")
        self.assertEqual(second["total_charged_tokens"], 7)

    def test_reserve_leaves_state_for_another_action(self):
        source = state(total=5, spent=2)
        backend = Backend([])
        result = run_action(backend, source, "continue",
                            ActionProtocol(finish_reserve=4), 43)
        self.assertEqual(result["status"], "infeasible")
        self.assertFalse(result["done"])
        self.assertEqual(result["next_state"]["prefix_ids"], source["prefix_ids"])
        self.assertEqual(result["next_state"]["state_id"], source["state_id"])
        self.assertEqual(backend.calls, [])

    def test_gold_and_bf_are_not_actions_here(self):
        backend = Backend([])
        with self.assertRaisesRegex(ValueError, "gold"):
            run_action(backend, {**state(), "gold_answer": "42"}, "continue",
                       ActionProtocol(), 43)
        with self.assertRaisesRegex(ValueError, "only the continue"):
            run_action(backend, state(), "budget_forcing", ActionProtocol(), 43)


if __name__ == "__main__":
    unittest.main()
