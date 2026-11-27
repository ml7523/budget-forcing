"""The common-policy boundary enforces one global generated/control-token cap."""

import unittest

from sllm_exp.common_policy import invoke_common_policy, load_common_policy


class CommonPolicyTests(unittest.TestCase):
    state = dict(state_id="post-action", problem_id="p", prompt_ids=[99],
                 prefix_ids=[1, 2], total_budget=10, spent_tokens=4)
    sampling = dict(temperature=0.7, top_p=0.9, top_k=20)

    @staticmethod
    def result():
        return dict(done=True, final_answer="42", finish_reason="eos", latency_sec=0.1,
                    delta_generated_tokens=3, delta_inserted_tokens=1,
                    delta_charged_tokens=4, total_charged_tokens=8)

    def invoke(self, result):
        return invoke_common_policy(lambda *a, **kw: result, self.state, object(),
                                    seed=43, sampling=self.sampling)

    def test_no_reasoning_text_is_required_for_final_answer(self):
        result = self.invoke(self.result())
        self.assertEqual(result["traces"][0]["delta_charged_tokens"], 4)
        self.assertNotIn("raw_response", result["traces"][0])

    def test_explicit_traces_must_account_for_all_new_tokens(self):
        result = self.result()
        result["traces"] = [dict(generated_ids=[3, 4, 0], inserted_ids=[8],
                                 delta_generated_tokens=3, delta_inserted_tokens=1,
                                 delta_charged_tokens=4)]
        self.assertEqual(self.invoke(result)["traces"], result["traces"])
        result["traces"][0]["generated_ids"].pop()
        with self.assertRaisesRegex(ValueError, "token IDs"):
            self.invoke(result)

    def test_invalid_terminal_outcomes_are_rejected(self):
        cases = [None, {}, {**self.result(), "done": False},
                 {**self.result(), "gold_answer": "42"},
                 {**self.result(), "final_answer": 42},
                 {**self.result(), "state_id": "different-state"},
                 {**self.result(), "problem_id": "different-problem"},
                 {**self.result(), "latency_sec": float("nan")},
                 {**self.result(), "finish_reason": ""}]
        for result in cases:
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.invoke(result)

    def test_overbudget_double_history_and_invalid_costs_are_rejected(self):
        for changes in (dict(delta_generated_tokens=7, delta_charged_tokens=8, total_charged_tokens=12),
                        dict(total_charged_tokens=12),  # History charged twice.
                        dict(delta_generated_tokens=-1),
                        dict(delta_generated_tokens=True),
                        dict(delta_charged_tokens=3),
                        dict(finish_reason="budget_exhausted"),
                        dict(traces=[dict(delta_generated_tokens=0, delta_inserted_tokens=0,
                                          delta_charged_tokens=0)])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.invoke({**self.result(), **changes})

    def test_dynamic_policy_loader_requires_callable(self):
        self.assertIs(load_common_policy("sllm_exp.common_policy:invoke_common_policy"),
                      invoke_common_policy)
        for spec in ("missing_separator", "sllm_exp.common_policy:math"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                load_common_policy(spec)


if __name__ == "__main__":
    unittest.main()
