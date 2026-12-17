"""Problems: MATH-500 test slices (evaluation) and a MATH train-split dev set.

The dev set trains the forecaster and picks thresholds. It comes from the
original MATH *train* split, which is disjoint from MATH-500 (a subset of the
MATH test split); we still drop exact text matches to be safe. Never tune on
MATH-500 indices 10-109 (the team's evaluation slice) or 0-9 (smoke tests).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MATH500_NAME = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"   # same pin as budget-forcing
MATH500_JSONL_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
DEV_NAME = "EleutherAI/hendrycks_math"
DEV_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"     # checked 2026-11-07
DEV_SUBJECTS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
)


@dataclass(frozen=True)
class Problem:
    uid: str
    question: str
    gold: str
    source: str                 # "math500" | "math_train"
    index: int                  # absolute row index in the source split
    source_id: str | None = None
    level: str | None = None
    subject: str | None = None

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "Problem":
        return cls(**data)


def _opt_str(value) -> str | None:
    return None if value is None else str(value)


def math500_problems(rows, start: int, num: int) -> list[Problem]:
    rows = list(rows)
    if start < 0 or num < 1 or start + num > len(rows):
        raise ValueError(f"invalid MATH-500 slice [{start}, {start + num}) of {len(rows)} rows")
    problems = []
    for index in range(start, start + num):
        row = rows[index]
        problems.append(Problem(
            uid=f"math500:{index}", question=row["problem"], gold=str(row["answer"]).strip(),
            source="math500", index=index, source_id=row.get("unique_id"),
            level=_opt_str(row.get("level")), subject=row.get("subject"),
        ))
    return problems


def read_math500_jsonl(path: str | Path, expected_sha256: str | None = MATH500_JSONL_SHA256) -> list[dict]:
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"MATH-500 jsonl sha256 {digest} != {expected_sha256}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 500:
        raise ValueError(f"expected 500 MATH-500 rows, got {len(rows)}")
    return rows


def load_math500_rows(jsonl: str | Path | None = None, revision: str = MATH500_REVISION) -> list[dict]:
    if jsonl is not None:
        return read_math500_jsonl(jsonl)
    from datasets import load_dataset   # lazy: tests never need the network
    return list(load_dataset(MATH500_NAME, split="test", revision=revision))


def load_math500(start: int, num: int, jsonl: str | Path | None = None,
                 revision: str = MATH500_REVISION) -> list[Problem]:
    return math500_problems(load_math500_rows(jsonl, revision), start, num)


def last_boxed(text: str) -> str | None:
    """Brace-matched content of the last \\boxed{...} or \\fbox{...}, or None."""
    found = None
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, start = 1, match.end()
        for i in range(start, len(text)):
            char = text[i]
            if char in "{}" and text[i - 1] != "\\":
                depth += 1 if char == "{" else -1
                if depth == 0:
                    found = text[start:i]
                    break
    if found is None:
        return None
    found = found.strip()
    return found or None


def normalize_question(text: str) -> str:
    return " ".join(text.split())


def clean_dev_gold(answer: str) -> str:
    """MATH train solutions sometimes box 'k = -33/2'; MATH-500 golds keep only the value.

    Only strips the assignment when the right side is a constant (no free
    letters once LaTeX commands are removed), so 'y = 2x + 3' stays an equation.
    """
    match = re.fullmatch(r"\s*[A-Za-z]\s*=\s*(.+?)\s*", answer, flags=re.S)
    if not match:
        return answer
    value = match.group(1)
    if re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", value)):
        return answer
    return value


def dev_problems(rows_by_subject: dict, n: int, seed: int, exclude_questions=(),
                 levels: tuple[str, ...] | None = None) -> list[Problem]:
    """Uniform random sample of eligible train problems (MATH-500 is a uniform test sample)."""
    excluded = {normalize_question(q) for q in exclude_questions}
    pool = []
    for subject in sorted(rows_by_subject):
        for row_index, row in enumerate(rows_by_subject[subject]):
            if levels and row.get("level") not in levels:
                continue
            if normalize_question(row["problem"]) in excluded:
                continue
            gold = last_boxed(row["solution"])
            if gold is None:
                continue
            gold = clean_dev_gold(gold)
            pool.append(Problem(
                uid=f"math_train:{subject}:{row_index}", question=row["problem"], gold=gold,
                source="math_train", index=row_index, level=_opt_str(row.get("level")),
                subject=subject,
            ))
    if n > len(pool):
        raise ValueError(f"asked for {n} dev problems, only {len(pool)} eligible")
    random.Random(seed).shuffle(pool)
    return pool[:n]


def load_math_train_dev(n: int, seed: int = 0, levels: tuple[str, ...] | None = None,
                        math500_jsonl: str | Path | None = None,
                        revision: str = DEV_REVISION) -> list[Problem]:
    from datasets import load_dataset   # lazy
    rows = {s: list(load_dataset(DEV_NAME, s, split="train", revision=revision)) for s in DEV_SUBJECTS}
    exclude = [row["problem"] for row in load_math500_rows(math500_jsonl)]
    return dev_problems(rows, n, seed, exclude, levels)


def write_problems(path: str | Path, problems: list[Problem]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for problem in problems:
            handle.write(json.dumps(problem.to_json(), ensure_ascii=False) + "\n")


def read_problems(path: str | Path) -> list[Problem]:
    with Path(path).open(encoding="utf-8") as handle:
        return [Problem.from_json(json.loads(line)) for line in handle if line.strip()]
