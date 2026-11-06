"""Compare a teammate's saved CSV inputs against the pinned local MATH-500.

This does not claim evaluator equivalence or regenerate any response.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .data import load_math500


REQUIRED = {"problem_id", "unique_id", "question", "gold_answer"}


def compare_csv(path: Path, start: int = 10, count: int = 100) -> dict:
    dataset = load_math500()
    expected_ids = set(range(start, start + count))
    seen: set[int] = set()
    mismatches: list[dict] = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {sorted(missing)}")
        for csv_line, row in enumerate(reader, start=2):
            index = int(row["problem_id"])
            if index in seen:
                mismatches.append({"line": csv_line, "index": index, "field": "duplicate_id"})
            seen.add(index)
            if index not in expected_ids:
                mismatches.append({"line": csv_line, "index": index, "field": "unexpected_id"})
                continue
            expected = dataset[index]
            for csv_field, dataset_field in (
                ("unique_id", "unique_id"), ("question", "problem"),
                ("gold_answer", "answer"),
            ):
                actual = row[csv_field].strip() if csv_field == "gold_answer" else row[csv_field]
                wanted = expected[dataset_field].strip() if csv_field == "gold_answer" else expected[dataset_field]
                if actual != wanted:
                    mismatches.append({"line": csv_line, "index": index, "field": csv_field})
    for index in sorted(expected_ids - seen):
        mismatches.append({"index": index, "field": "missing_id"})
    return {"reference_csv": str(path), "expected_count": count,
            "seen_count": len(seen), "mismatch_count": len(mismatches),
            "mismatches": mismatches}


def main() -> int:
    parser = argparse.ArgumentParser(description="Check reference CSV question alignment")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--start-index", type=int, default=10)
    parser.add_argument("--num-problems", type=int, default=100)
    args = parser.parse_args()
    report = compare_csv(args.csv, args.start_index, args.num_problems)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["mismatch_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
