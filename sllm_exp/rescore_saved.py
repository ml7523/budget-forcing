"""Offline v5 rescore of saved BF/Single JSONL; never edits original results."""

import argparse
import hashlib
import json
from pathlib import Path

from .scoring import load_shared_scorer, resolve_sc_repo, score_final


def rescore(path: Path, output: Path, *, sc_repo: Path | None = None) -> dict:
    scorer_path = resolve_sc_repo(sc_repo)
    scorer = load_shared_scorer(scorer_path)
    if output.exists():
        raise FileExistsError(f"Output exists: {output}")
    source = path.read_bytes()
    rows = []
    for line_number, line in enumerate(source.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        for item in record["results"]:
            response = item["final_text"] if item["final_channel_present"] else None
            new = score_final(item["gold"], response, item["problem"], scorer_path)
            rows.append({"index": item["index"], "unique_id": item["unique_id"],
                         "rollout": item["rollout"],
                         "old_evaluation_version": item["evaluation_version"],
                         "old_extracted_answer": item["extracted_answer"],
                         "old_voted_answer": item["voted_answer"],
                         "old_has_answer": item["has_answer"],
                         "old_correct": item["correct"], **new})
    summary = {
        "source": str(path), "source_sha256": hashlib.sha256(source).hexdigest(),
        "evaluation_version": scorer.EVALUATION_VERSION,
        "scorer_sha256": {
            name: hashlib.sha256((scorer_path / name).read_bytes()).hexdigest()
            for name in ("src/evaluation/math500.py", "src/evaluation/normalization.py")},
        "rows": len(rows),
        "old_correct": sum(row["old_correct"] for row in rows),
        "correct": sum(row["correct"] for row in rows),
        "old_has_answer": sum(row["old_has_answer"] for row in rows),
        "has_answer": sum(row["has_answer"] for row in rows),
        "changed_indices": [row["index"] for row in rows if
                            (row["old_extracted_answer"] != row["extracted_answer"] or
                             row["old_voted_answer"] != row["voted_answer"] or
                             row["old_correct"] != row["correct"])],
        "note": "Scores come from saved outputs; no model generation was run.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = output.with_suffix(".summary.json")
    if summary_path.exists():
        output.unlink()
        raise FileExistsError(f"Summary exists: {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sc-repo", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(rescore(args.input, args.output, sc_repo=args.sc_repo), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
