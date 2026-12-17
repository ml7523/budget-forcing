"""Pinned MATH-500 input and split validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "math500_test.jsonl"
SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SOURCE = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"


@dataclass(frozen=True)
class SharedBaseline:
    rows: list[dict]
    protocol: dict
    file_hashes: dict[str, str]
    sha256: str
    directory: Path


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path.name}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object in {path.name}:{line_number}")
            rows.append(row)
    return rows


def load_shared_baseline(directory: Path) -> SharedBaseline:
    """Read the fixed original-problem set without feeding gold to the model."""
    directory = directory.resolve()
    names = ("problems.jsonl", "problems_nogold.jsonl", "prompts_nogold.jsonl",
             "prompt.txt", "protocol.json", "selection.json", "uids.txt")
    expected = json.loads((directory / "SHA256SUMS.json").read_text(encoding="utf-8"))
    hashes = {}
    for name in names:
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if expected.get(name) != digest:
            raise ValueError(f"Shared baseline checksum mismatch: {name}")
        hashes[name] = digest
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if (protocol.get("format_version") != "shared-original-problem-baseline-v1" or
            protocol.get("prompt_sha256") != hashes["prompt.txt"]):
        raise ValueError("Unsupported shared baseline protocol or prompt checksum")
    problems = _read_jsonl(directory / "problems.jsonl")
    nogold = _read_jsonl(directory / "problems_nogold.jsonl")
    prompts = _read_jsonl(directory / "prompts_nogold.jsonl")
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    uids = (directory / "uids.txt").read_text(encoding="utf-8").splitlines()
    if not (len(problems) == len(nogold) == len(prompts) == len(uids) == 200):
        raise ValueError("Shared baseline must contain 200 aligned problems")
    if len(set(uids)) != 200:
        raise ValueError("Shared baseline UIDs must be unique")
    if selection.get("selected_uids") != uids:
        raise ValueError("Shared baseline UIDs differ from audited selection")
    rows = []
    for index, (problem, public, prompt, uid) in enumerate(zip(problems, nogold, prompts, uids)):
        if (not isinstance(uid, str) or not uid or
                set(problem) != {"uid", "question", "gold", "source", "index",
                                 "source_id", "level", "subject"} or
                problem["source"] != "math_train" or
                problem.get("uid") != uid or
                public != {"uid": uid, "question": problem.get("question")} or
                set(prompt) != {"uid", "question", "prompt_ids"} or
                prompt["uid"] != uid or prompt["question"] != problem.get("question") or
                not isinstance(problem.get("question"), str) or
                not isinstance(problem.get("gold"), str) or not problem["gold"].strip() or
                not isinstance(prompt["prompt_ids"], list) or
                not prompt["prompt_ids"] or
                any(type(token) is not int or token < 0 for token in prompt["prompt_ids"])):
            raise ValueError(f"Misaligned or invalid shared baseline row {index}")
        rows.append({"unique_id": uid, "problem": problem["question"],
                     "answer": problem["gold"], "prompt_ids": prompt["prompt_ids"]})
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return SharedBaseline(rows, protocol, hashes, fingerprint, directory)


def load_math500(path: Path = DATA_PATH) -> list[dict]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if path.resolve() == DATA_PATH.resolve() and digest != SHA256:
        raise ValueError(f"MATH-500 checksum mismatch: {digest}")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != 500:
        raise ValueError(f"Expected 500 MATH-500 rows, got {len(rows)}")
    for i, row in enumerate(rows):
        if not all(key in row for key in ("problem", "answer", "unique_id")):
            raise ValueError(f"Missing required fields at row {i}")
    return rows


def select_rows(rows: list[dict], start: int, count: int) -> list[tuple[int, dict]]:
    if start < 0 or count < 1 or start + count > len(rows):
        raise ValueError("Invalid dataset slice")
    return list(enumerate(rows[start : start + count], start=start))
