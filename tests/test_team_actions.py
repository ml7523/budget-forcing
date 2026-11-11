"""Contract checks for the team's terminal Continue/BF interface."""

import copy
import unittest

from sllm_exp.backend import Chunk
from sllm_exp.team_actions import ActionProtocol, run_action


class Backend:
    think_end_id = 7
    eos_ids = {0}

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.calls = []

    def encode(self, text):
        return {" Wait": [8], "</think>\n\n": [7, 9]}[text]

    def decode(self, ids):
        return "".join({0: "<|im_end|>", 3: "more", 4: "Final answer: ",
                        5: "42", 7: "</think>"}.get(t, "") for t in ids)

    def decode_clean(self, ids):
        return self.decode(ids).replace("<|im_end|>", "")

    def generate(self, context, limit, seed, stop_on_think_end=False, **sampling):
        self.calls.append((list(context), limit, seed, stop_on_think_end, sampling))
        chunk = self.chunks.pop(0)
        assert len(chunk.ids) <= limit
        return chunk


def state(total=20, spent=2):
    return {"state_id": "s001", "problem_id": "math_123", "prompt_ids": [99],
            "prefix_ids": [1, 2], "total_budget": total, "spent_tokens": spent}


class TeamActionTests(unittest.TestCase):
    def test_continue_uses_exact_prefix_reserve_and_shared_forced_answer(self):
        source = state(total=10, spent=4)
        original = copy.deepcopy(source)
        backend = Backend([Chunk([3], "length", 0), Chunk([4, 5, 0], "eos", 0)])
        result = run_action(backend, source, "continue",
                            ActionProtocol(delta=5, finish_reserve=4), 43)
        self.assertEqual(source, original)
        self.assertEqual(backend.calls[0][0:2], ([99, 1, 2], 2))
        self.assertTrue(backend.calls[0][3])
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 7, 9])
        self.assertEqual(result["intermediate"]["spent_tokens"], 5)
        self.assertEqual(result["delta_generated_tokens"], 4)
        self.assertEqual(result["delta_inserted_tokens"], 2)
        self.assertEqual(result["total_charged_tokens"], 10)
        self.assertEqual(result["finish_reason"], "forced_answer")
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["final_text"], "Final answer: 42")

    def test_bf_wait_and_rejected_close_are_charged_inside_action(self):
        backend = Backend([Chunk([3, 7], "think_end", 0), Chunk([3], "length", 0),
                           Chunk([4, 5, 0], "eos", 0)])
        result = run_action(backend, state(), "budget_forcing",
                            ActionProtocol(delta=6, finish_reserve=4), 43)
        self.assertEqual(backend.calls[1][0], [99, 1, 2, 3, 8])
        self.assertEqual(backend.calls[2][0], [99, 1, 2, 3, 8, 3, 7, 9])
        self.assertEqual(result["intermediate"]["prefix_len"], 5)
        self.assertEqual(result["intermediate"]["spent_tokens"], 6)
        self.assertEqual(result["delta_generated_tokens"], 6)
        self.assertEqual(result["delta_inserted_tokens"], 3)
        self.assertEqual(result["total_charged_tokens"], 11)
        self.assertEqual(result["traces"][1]["rejected_ids"], [7])

    def test_think_to_budget_reserves_room_and_keeps_natural_close(self):
        backend = Backend([Chunk([3], "length", 0), Chunk([3, 7], "think_end", 0),
                           Chunk([4, 0], "eos", 0)])
        result = run_action(backend, state(total=12), "continue",
                            ActionProtocol(delta=1, finish_reserve=4), 43,
                            finish="think_to_budget")
        self.assertEqual(backend.calls[1][1], 5)
        self.assertEqual(backend.calls[2][0], [99, 1, 2, 3, 3, 7])
        self.assertEqual(result["delta_inserted_tokens"], 0)
        self.assertEqual(result["finish_reason"], "natural_answer")
        self.assertLessEqual(result["total_charged_tokens"], 12)

    def test_insufficient_room_and_gold_rejected(self):
        backend = Backend([])
        result = run_action(backend, state(total=5, spent=2), "continue",
                            ActionProtocol(finish_reserve=4), 43)
        self.assertEqual(result["status"], "infeasible")
        self.assertEqual(backend.calls, [])
        with self.assertRaisesRegex(ValueError, "gold"):
            run_action(backend, {**state(), "gold_answer": "42"}, "continue",
                       ActionProtocol(), 43)


if __name__ == "__main__":
    unittest.main()
