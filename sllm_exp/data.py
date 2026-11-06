"""Pinned MATH-500 input and split validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[1] / "math500_test.jsonl"
SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SOURCE = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"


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
        raise ValueError("Invalid MATH-500 slice")
    return list(enumerate(rows[start : start + count], start=start))
