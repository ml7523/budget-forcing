"""Offline gate against the SC repository's committed v4 benchmark CSVs."""

import csv
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from sllm_exp.data import load_math500
from sllm_exp.scoring import load_shared_scorer, resolve_sc_repo, score_final
from sllm_exp.rescore_saved import rescore


class ArchivedAlignmentTests(unittest.TestCase):
    def test_saved_bf_single_v5_rescore_changes_only_bf_wrapped_labels(self):
        try:
            import math_verify  # noqa: F401
        except ImportError:
            self.skipTest("math-verify is not installed")
        root = Path(__file__).resolve().parents[1] / "results"
        with TemporaryDirectory() as tmp:
            for name, expected in (("bf_test100", (58, 59, 80, 82, [92, 108])),
                                   ("single_test100", (52, 52, 58, 58, []))):
                with self.subTest(name=name):
                    summary = rescore(root / name / "results.jsonl",
                                      Path(tmp) / f"{name}.jsonl")
                    self.assertEqual((summary["old_correct"], summary["correct"],
                                      summary["old_has_answer"], summary["has_answer"],
                                      summary["changed_indices"]), expected)

    def test_saved_single_and_sc_still_score_57_and_40(self):
        try:
            import math_verify  # noqa: F401
        except ImportError:
            self.skipTest("math-verify is not installed")
        repo = resolve_sc_repo()
        scorer = load_shared_scorer(repo)
        benchmark = repo / "results/baselines/single_sc/benchmark"
        dataset = load_math500()
        for suffix, expected_correct in (("*7e9a009c.csv", 57),
                                         ("*b76c079e.csv", 40)):
            with self.subTest(suffix=suffix):
                paths = list(benchmark.glob(suffix))
                self.assertEqual(len(paths), 1)
                with paths[0].open(newline="", encoding="utf-8") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 100)
                correct = 0
                for row in rows:
                    index = int(row["problem_id"])
                    self.assertEqual(row["question"], dataset[index]["problem"])
                    self.assertEqual(row["gold_answer"], dataset[index]["answer"])
                    answers = [scorer.extract_math_answer(text) if complete else None
                               for text, complete in zip(
                                   json.loads(row["responses"]),
                                   json.loads(row["has_thinking_end"]))]
                    self.assertEqual(answers, json.loads(row["sample_answers"]), index)
                    voted = scorer.math_majority_vote(answers, question=row["question"])
                    self.assertEqual(voted or "", row["voted_answer"], index)
                    is_correct = scorer.math_answers_equivalent(
                        row["gold_answer"], voted, question=row["question"])
                    self.assertEqual(int(is_correct), int(row["correct"]), index)
                    correct += int(is_correct)
                self.assertEqual(correct, expected_correct)

                if expected_correct == 57:  # Existing one-sample control.
                    for row in rows:
                        complete = json.loads(row["has_thinking_end"])[0]
                        response = json.loads(row["responses"])[0] if complete else None
                        bf_score = score_final(row["gold_answer"], response, row["question"], repo)
                        self.assertEqual(bf_score["extracted_answer"],
                                         json.loads(row["sample_answers"])[0])
                        self.assertEqual(bf_score["voted_answer"] or "", row["voted_answer"])
                        self.assertEqual(int(bf_score["correct"]), int(row["correct"]))


if __name__ == "__main__":
    unittest.main()
