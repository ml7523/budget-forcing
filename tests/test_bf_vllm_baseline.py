"""BF vLLM accounting and request-latency checks without a GPU."""

import itertools
from types import SimpleNamespace
import unittest

from scripts.bf_vllm_baseline import (account_sample, run_batch, score_with_team_v5,
                                     summarize, timed_generate)


THINK_START = 151667
THINK_END = 151668
EOS = 151645


class Tokenizer:
    eos_token_id = EOS
    eos_token_ids = EOS  # Qwen's tokenizer can expose this as a single integer.

    def encode(self, text, add_special_tokens=False):
        return {'<think>': [THINK_START], '</think>': [THINK_END],
                'Wait': [42]}[text]

    def decode(self, ids, skip_special_tokens=False):
        parts = {THINK_START: '<think>', THINK_END: '</think>', EOS: '<|im_end|>',
                 4: 'Final answer: 2', 42: 'Wait'}
        if skip_special_tokens:
            ids = [token for token in ids if token not in (THINK_START, THINK_END, EOS)]
        return ''.join(parts.get(token, 'x') for token in ids)


def sample(ids, reason, stop=None):
    return SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=stop)


class Engine:
    def __init__(self, plans):
        self.plans = plans
        self.calls = []
        self.llm_engine = SimpleNamespace(
            step=self._step,
            get_model_config=lambda: SimpleNamespace(
                hf_config=SimpleNamespace(eos_token_id=EOS)))

    def _step(self):
        return self.current

    def generate(self, prompts, parameters):
        planned = self.plans.pop(0)
        self.calls.append((prompts, parameters))
        self.current = [SimpleNamespace(
            request_id=f'{len(self.calls)}:{i}', finished=True,
            prompt_token_ids=prompt['prompt_token_ids'], outputs=[out])
            for i, (prompt, out) in enumerate(zip(prompts, planned))]
        assert len(self.current) == len(prompts)
        self.llm_engine.step()
        return self.current


class BFVLLMTests(unittest.TestCase):
    def test_hidden_stops_are_charged_once_and_cannot_overrun(self):
        args = dict(thinking=True, think_end_id=THINK_END,
                    eos_ids={EOS}, eos_id=EOS, limit=2)
        self.assertEqual(account_sample(sample([10], 'stop', THINK_END), **args),
                         ([10, THINK_END], 'think_end', 1, 0))
        self.assertEqual(account_sample(sample([10, THINK_END], 'stop', THINK_END), **args),
                         ([10, THINK_END], 'think_end', 0, 0))
        self.assertEqual(account_sample(sample([4], 'stop'), **{**args, 'thinking': False}),
                         ([4, EOS], 'eos', 0, 1))
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            account_sample(sample([10, 11], 'stop', THINK_END), **args)

    def test_batched_bf_preserves_wait_and_forced_close_with_sc_style_latency(self):
        engine = Engine([
            [sample([11], 'stop', THINK_END), sample([21, 22, 23, 24, 25], 'length')],
            [sample([13], 'stop', THINK_END), sample([4], 'stop')],
            [sample([4], 'stop')],
        ])
        public = [dict(uid=f'u{i}', question='1+1', prompt_ids=[99, THINK_START])
                  for i in range(2)]
        ticks = itertools.count()
        rows, timings = run_batch(
            engine, Tokenizer(), public, budget=10, think_limit=6, max_waits=1,
            sampling_factory=lambda **kw: SimpleNamespace(**kw),
            clock=lambda: next(ticks))
        self.assertEqual([row['request_latency_seconds'] for row in rows], [7, 4])
        self.assertEqual([row['charged_tokens'] for row in rows], [7, 8])
        self.assertEqual([row['generated_tokens'] for row in rows], [6, 7])
        self.assertEqual([row['inserted_tokens'] for row in rows], [1, 1])
        self.assertEqual([row['rejected_think_end_tokens'] for row in rows], [1, 0])
        self.assertEqual([row['forced_think_end'] for row in rows], [False, True])
        self.assertEqual([row['answer_truncated'] for row in rows], [False, False])
        self.assertEqual([row['finish_reason'] for row in rows],
                         ['natural_think_end/eos', 'forced_think_end/eos'])
        self.assertEqual([row['thinking_generated_tokens'] for row in rows], [4, 5])
        self.assertEqual([row['answer_generated_tokens'] for row in rows], [2, 2])
        self.assertEqual([row['inferred_unreturned_eos'] for row in rows], [1, 1])
        self.assertTrue(all(row['final_channel_present'] for row in rows))
        self.assertIn('</think>', rows[0]['scorable_response'])
        self.assertNotIn('<|im_end|>', rows[0]['scorable_response'])
        self.assertIn('<|im_end|>', rows[0]['raw_response'])
        self.assertEqual(engine.calls[1][0][0]['prompt_token_ids'],
                         [99, THINK_START, 11, 42])
        self.assertEqual(engine.calls[1][0][1]['prompt_token_ids'],
                         [99, THINK_START, 21, 22, 23, 24, 25, THINK_END])
        self.assertEqual(len(timings), 3)
        self.assertEqual(sum(t['engine_wall_seconds'] for t in timings), 6)
        self.assertEqual([row['seed'] for row in rows], [42, 43])

    def test_resumed_sparse_batch_keeps_original_position_and_seed(self):
        engine = Engine([[sample([11], 'stop', THINK_END),
                          sample([12], 'stop', THINK_END)],
                         [sample([4], 'stop'), sample([4], 'stop')]])
        public = [dict(uid=f'u{i}', question='1+1', prompt_ids=[99, THINK_START],
                       problem_position=i) for i in (7, 9)]
        rows, _ = run_batch(
            engine, Tokenizer(), public, budget=10, think_limit=6,
            max_waits=0, batch_position=7, seed=123,
            sampling_factory=lambda **kw: SimpleNamespace(**kw))
        self.assertEqual([row['problem_position'] for row in rows], [7, 9])
        self.assertEqual([row['seed'] for row in rows], [130, 132])

    def test_wait_limit_never_overrides_thinking_budget(self):
        engine = Engine([[sample([11], 'stop', THINK_END)],
                         [sample([12], 'stop', THINK_END)],
                         [sample([4], 'stop')]])
        rows, _ = run_batch(
            engine, Tokenizer(),
            [dict(uid='u0', question='1+1', prompt_ids=[99, THINK_START])],
            budget=10, think_limit=7, max_waits=5,
            sampling_factory=lambda **kw: SimpleNamespace(**kw))
        self.assertEqual(rows[0]['wait_interventions'], 1)
        self.assertEqual(rows[0]['finish_reason'], 'natural_think_end/eos')
        self.assertLessEqual(rows[0]['charged_tokens'], 10)

    def test_timing_restores_engine_step_on_error(self):
        engine = Engine([])
        original = engine.llm_engine.step
        with self.assertRaises(IndexError):
            timed_generate(engine, [{}], [None])
        self.assertIs(engine.llm_engine.step, original)

    def test_scoring_uses_team_v5_functions_without_eos_rewrite(self):
        calls = []
        scorer = SimpleNamespace(
            EVALUATION_VERSION='math500-v5-wrapped-labels',
            extract_math_answer=lambda text: calls.append(text) or '2',
            math_majority_vote=lambda answers, question: answers[0],
            math_answers_equivalent=lambda gold, answer, question: gold == answer)
        result = score_with_team_v5(scorer, '2',
                                    '</think>Final answer: 2<|im_end|>', '1+1')
        self.assertEqual(calls, ['</think>Final answer: 2<|im_end|>'])
        self.assertTrue(result['correct'])
        self.assertEqual(result['evaluation_version'], 'math500-v5-wrapped-labels')

    def test_summary_uses_charged_tokens_not_kept_output_length(self):
        config = dict(total_budget=10, think_limit=6, max_waits=1,
                      evaluation_version='math500-v5-wrapped-labels')
        rows = [dict(problem_position=i, correct=i == 0, generated_tokens=6,
                     charged_tokens=7, request_latency_seconds=2+i,
                     has_answer=True, truncated=False, answer_truncated=False,
                     forced_think_end=False,
                     thinking_generated_tokens=4, answer_generated_tokens=2,
                     inserted_tokens=1, wait_interventions=1) for i in range(2)]
        result = summarize(rows, [{'engine_wall_seconds': 3}], config)
        self.assertEqual(result['accuracy'], 0.5)
        self.assertEqual(result['average_charged_tokens'], 7)
        self.assertEqual(result['average_generated_tokens'], 6)
        self.assertEqual(result['average_request_latency_seconds'], 2.5)
        self.assertEqual(result['total_wait_interventions'], 2)
        self.assertEqual(result['problems_with_wait'], 2)
        self.assertEqual(result['wait_intervention_distribution'], {'1': 2})
        self.assertFalse(result['complete'])


if __name__ == '__main__':
    unittest.main()
