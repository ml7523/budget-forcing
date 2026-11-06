"""Use the team's exact MATH-500 extractor, voter, and grader."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys


def resolve_sc_repo(path: Path | None = None) -> Path:
    if path is None:
        # Prefer the shared CACTest snapshot, which is accessible to the team
        # even when the SC development repository is private. Also support BF
        # as a subtree inside CACTest, and an independent sibling SC checkout.
        base = Path(__file__).resolve().parents[2]
        candidates = (base / "CACTest/self_consistency", base / "self_consistency")
        path = next((p for p in candidates if (p / "src/evaluation/math500.py").is_file()),
                    candidates[0])
    path = path.expanduser().resolve()
    required = path / "src/evaluation/math500.py"
    if not required.is_file():
        raise FileNotFoundError(
            f"Shared scorer not found at {required}; clone CACTest beside budget_forcing "
            "or pass --sc-repo /path/to/CACTest/self_consistency"
        )
    return path


@lru_cache(maxsize=4)
def load_shared_scorer(path: Path):
    path = resolve_sc_repo(path)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from src.evaluation import math500
    loaded = Path(math500.__file__).resolve()
    if not loaded.is_relative_to(path):
        raise RuntimeError(f"Imported scorer from unexpected path: {loaded}")
    return math500


def extract_final_candidate(final_text: str | None, sc_repo: Path | None = None) -> str | None:
    if not final_text:
        return None
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    return scorer.extract_math_answer(final_text.replace("<|im_end|>", ""))


def score_final(gold: str, final_text: str | None, question: str,
                sc_repo: Path | None = None) -> dict:
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    # For one BF trajectory, use the same one-sample vote as the historical
    # Single baseline. An unparseable candidate abstains.
    candidate = extract_final_candidate(final_text, sc_repo)
    voted = scorer.math_majority_vote([candidate], question=question)
    return {
        "correct": bool(scorer.math_answers_equivalent(gold.strip(), voted, question=question)),
        "has_answer": voted is not None,
        "extracted_answer": candidate,
        "voted_answer": voted,
        "abstained": voted is None,
        "evaluation_version": scorer.EVALUATION_VERSION,
    }
