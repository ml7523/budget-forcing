"""Run Continue/BF on team-provided, token-exact truncated states.

This entry point never creates or edits shared states. The optional gold label
is kept outside the action and used only for offline terminal grading.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path

from .controller_actions import (
    CONTINUE_FINISH_DEFAULTS, CONTINUE_POLICY, STATE_METADATA, _state, continue_protocol, run_action,
)
from .scoring import load_shared_scorer, resolve_sc_repo


STATE_FIELDS = (
    "state_id", "problem_id", "prompt_ids", "prefix_ids", "total_budget", "spent_tokens",
    "remaining_tokens", "parent_state_id", *STATE_METADATA,
)


def load_states(path: Path, *, model_name: str, limit: int | None = None,
                evaluate: bool = False, labels_path: Path | None = None
                ) -> tuple[list[dict], dict, str]:
    """Validate source rows before model loading; separate labels from states."""
    source = path.read_bytes()
    states, labels, seen = [], {}, set()
    for line_number, line in enumerate(source.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Line {line_number}: state must be an object")
        for key in STATE_FIELDS[:6]:
            if key not in row:
                raise ValueError(f"Line {line_number}: missing {key}")
        sid = row["state_id"]
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f"Line {line_number}: empty or duplicate state_id")
        seen.add(sid)
        prompt, prefix = row["prompt_ids"], row["prefix_ids"]
        total, spent = row["total_budget"], row["spent_tokens"]
        if (not isinstance(row["problem_id"], (str, int)) or
                isinstance(row["problem_id"], bool) or
                not isinstance(prompt, list) or not prompt or
                not isinstance(prefix, list) or
                any(type(token) is not int or token < 0 for token in prompt + prefix) or
                type(total) is not int or type(spent) is not int or
                total < 1 or not 0 <= len(prefix) <= spent <= total):
            raise ValueError(f"Line {line_number}: invalid token state or budget")
        if "remaining_tokens" in row and (type(row["remaining_tokens"]) is not int or
                                          row["remaining_tokens"] != total - spent):
            raise ValueError(f"Line {line_number}: inconsistent remaining_tokens")
        if any(row.get(key, model_name) != model_name for key in ("model", "model_name")):
            raise ValueError(f"Line {line_number}: state model differs from --model-name")
        if "question" in row and not isinstance(row["question"], str):
            raise ValueError(f"Line {line_number}: question must be a string")
        if evaluate and labels_path is None:
            gold = row.get("gold_answer")
            if not isinstance(gold, (str, int, float)) or isinstance(gold, bool):
                raise ValueError(f"Line {line_number}: --evaluate requires gold_answer")
            labels[sid] = str(gold).strip()
        states.append({key: row[key] for key in STATE_FIELDS if key in row})
    if not states:
        raise ValueError("Shared-state file is empty")
    if limit is not None:
        states = states[:limit]
    if evaluate and labels_path is not None:
        if path.resolve() == labels_path.resolve():
            raise ValueError("Labels must be a separate file from shared states")
        for line_number, line in enumerate(labels_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("state_id"), str):
                raise ValueError(f"Labels line {line_number}: invalid state_id")
            sid, gold = row["state_id"], row.get("gold_answer")
            if sid in labels or not isinstance(gold, (str, int, float)) or isinstance(gold, bool):
                raise ValueError(f"Labels line {line_number}: duplicate state_id or invalid gold_answer")
            labels[sid] = str(gold).strip()
        missing = {state["state_id"] for state in states} - labels.keys()
        if missing:
            raise ValueError(f"Labels missing {len(missing)} selected state_id(s)")
    labels = {state["state_id"]: labels[state["state_id"]] for state in states} if evaluate else {}
    return states, labels, hashlib.sha256(source).hexdigest()


def _write_jsonl(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _versions() -> dict:
    packages = {}
    for name in ("torch", "transformers", "accelerate", "math-verify"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def main(argv=None, *, backend_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision")
    parser.add_argument("--quantization", choices=["none", "bnb4"], default="none")
    parser.add_argument("--sc-repo", type=Path)
    parser.add_argument("--action", choices=["continue", "budget_forcing", "bf"], required=True)
    parser.add_argument("--action-budget", type=int, default=512)
    parser.add_argument("--max-waits", type=int, default=1)
    parser.add_argument("--finish-reserve", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--force-text", default=CONTINUE_FINISH_DEFAULTS["force_text"],
                        help="Continue closing text inserted before the answer")
    parser.add_argument("--answer-max-tokens", type=int, default=CONTINUE_FINISH_DEFAULTS["answer_max_tokens"],
                        help="Continue answer generation cap within the remaining budget")
    parser.add_argument("--rollout-seeds", nargs="+", type=int, default=[43, 44])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    finishing = parser.add_mutually_exclusive_group()
    finishing.add_argument("--finish", action="store_true",
                          help="Run the optional finisher using only the remaining global budget")
    finishing.add_argument("--step-only", action="store_false", dest="finish",
                          help="Return only the action step (default)")
    parser.set_defaults(finish=False)
    parser.add_argument("--max-states", type=int)
    parser.add_argument("--evaluate", action="store_true",
                        help="Grade only terminal outcomes, in a separate file")
    parser.add_argument("--labels", type=Path,
                        help="Separate state_id/gold_answer JSONL from the shared builder; use with --evaluate")
    args = parser.parse_args(argv)
    if (args.action_budget < 1 or args.max_waits < 0 or
            args.max_states is not None and args.max_states < 1):
        parser.error("action-budget and max-states must be positive; max-waits must be nonnegative")
    if (not args.rollout_seeds or len(set(args.rollout_seeds)) != len(args.rollout_seeds) or
            any(type(s) is not int or not 0 <= s < 2**32 for s in args.rollout_seeds)):
        parser.error("rollout-seeds must be distinct 32-bit nonnegative integers")
    if args.labels is not None and not args.evaluate:
        parser.error("--labels requires --evaluate")
    is_continue = args.action == "continue"
    if is_continue and args.evaluate and args.labels is None:
        parser.error("Continue --evaluate requires a separate --labels file")
    if is_continue and args.finish and args.answer_max_tokens < 1:
        parser.error("answer-max-tokens must be positive")
    if args.finish_reserve is not None:
        import warnings
        warnings.warn("--finish-reserve is ignored: action allocation is min(action-budget, remaining).",
                      UserWarning, stacklevel=2)
    if (not math.isfinite(args.temperature) or not 0 < args.temperature or
            not math.isfinite(args.top_p) or not 0 < args.top_p <= 1 or
            args.top_k < 0):
        parser.error("Invalid action sampling parameters")
    try:
        states, labels, source_hash = load_states(
            args.states, model_name=args.model_name, limit=args.max_states,
            evaluate=args.evaluate, labels_path=args.labels,
        )
        sc_repo = resolve_sc_repo(args.sc_repo)
        scorer = load_shared_scorer(sc_repo)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    paths = {"outcomes": args.output,
             "manifest": args.output.with_suffix(".manifest.json"),
             "summary": args.output.with_suffix(".summary.json")}
    if args.evaluate:
        paths["graded"] = args.output.with_suffix(".graded.jsonl")
    if (len({p.resolve() for p in paths.values()}) != len(paths) or
            args.states.resolve() in {p.resolve() for p in paths.values()} or
            args.labels is not None and args.labels.resolve() in {p.resolve() for p in paths.values()} or
            any(p.exists() for p in paths.values())):
        parser.error("Output paths must be distinct, new, and separate from shared states")
    protocol = {"action_budget": args.action_budget, "finish": args.finish}
    if not is_continue:
        protocol["max_waits"] = args.max_waits
    for key in ("temperature", "top_p", "top_k"):
        if getattr(args, key) is not None:
            protocol[key] = getattr(args, key)
    if backend_factory is None:
        from .backend import HFBackend
        backend_factory = HFBackend
    backend = backend_factory(args.model_name, revision=args.revision,
                              quantization=args.quantization)
    for state in states:
        _state(state, backend)  # Reject mismatched provenance before creating output files.
    if is_continue:
        protocol.update(continue_policy=CONTINUE_POLICY,
                        suppressed_token_ids=sorted({backend.think_end_id} | backend.eos_ids),
                        finish_mode="answer_now" if args.finish else "step_only")
        if args.finish:
            options = {key: getattr(args, key) for key in CONTINUE_FINISH_DEFAULTS}
            settings, force_ids = continue_protocol(backend, options)
            protocol.update(settings, force_token_ids=force_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        handles = {key: stack.enter_context(path.open("x", encoding="utf-8"))
                   for key, path in paths.items()}
        root = Path(__file__).resolve().parents[1]
        code_files = ("sllm_exp/controller_actions.py", "sllm_exp/backend.py",
                      "sllm_exp/scoring.py", "sllm_exp/run_shared_states.py")
        manifest = {
            "experiment": "shared_state_continue_bf", "source_states_sha256": source_hash,
            "source_labels_sha256": (hashlib.sha256(args.labels.read_bytes()).hexdigest()
                                     if args.labels is not None else None),
            "selected_state_ids": [state["state_id"] for state in states],
            "config": {key: str(value) if isinstance(value, Path) else value
                       for key, value in vars(args).items()},
            "protocol": protocol, "evaluation_version": scorer.EVALUATION_VERSION,
            "scorer_sha256": {name: hashlib.sha256((sc_repo / name).read_bytes()).hexdigest()
                              for name in ("src/evaluation/math500.py",
                                           "src/evaluation/normalization.py")},
            "code_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                            for name in code_files},
            "model_revision": backend.model_revision(),
            "tokenizer_fingerprint": backend.tokenizer_fingerprint(),
            "generation_signature": backend.generation_signature(),
            "package_versions": _versions(),
            "identity_note": "States without provenance fields require team verification of model and tokenizer identity.",
        }
        json.dump(manifest, handles["manifest"], indent=2, ensure_ascii=False)
        handles["manifest"].write("\n")
        outcomes, graded = [], []
        for state in states:
            for rollout_id, seed in enumerate(args.rollout_seeds):
                outcome = run_action(state, backend, action=args.action,
                                     protocol=protocol, seed=seed, sc_repo=sc_repo)
                outcome.update(rollout_id=rollout_id, seed=seed)
                _write_jsonl(handles["outcomes"], outcome)
                outcomes.append(outcome)
                if args.evaluate:
                    correct = (int(scorer.math_answers_equivalent(
                        labels[state["state_id"]], outcome["final_answer"],
                        question=state.get("question", "")))
                        if outcome["status"] == "ok" and outcome["done"] else None)
                    row = {"state_id": state["state_id"], "rollout_id": rollout_id,
                           "seed": seed, "correct": correct,
                           "grading_scope": "terminal_outcome_only",
                           "evaluation_version": scorer.EVALUATION_VERSION}
                    if is_continue:
                        row.update(outcome_id=outcome["outcome_id"], final_answer=outcome["final_answer"])
                    _write_jsonl(handles["graded"], row)
                    graded.append(row)
                print(f"{state['state_id']} {args.action} rollout={rollout_id} "
                      f"done={outcome['done']} charged={outcome['delta_charged_tokens']}",
                      flush=True)
        summary = {
            "experiment": "shared_state_continue_bf", "complete": True,
            "is_full_problem_accuracy": False,
            "states": len(states), "unique_problems": len({str(s["problem_id"]) for s in states}),
            "recorded_outcomes": len(outcomes),
            "ok_outcomes": sum(o["status"] == "ok" for o in outcomes),
            "terminal_outcomes": sum(o["status"] == "ok" and o["done"] for o in outcomes),
            "outcomes_with_final_answer": sum(o["final_answer"] is not None for o in outcomes),
            "total_delta_generated_tokens": sum(o["delta_generated_tokens"] for o in outcomes),
            "total_delta_inserted_tokens": sum(o["delta_inserted_tokens"] for o in outcomes),
            "total_delta_charged_tokens": sum(o["delta_charged_tokens"] for o in outcomes),
            "terminal_scored_outcomes": sum(r["correct"] is not None for r in graded),
            "correct_terminal_outcomes": (sum(r["correct"] for r in graded if r["correct"] is not None)
                                          if args.evaluate else None),
            "note": "Each seed starts from the same saved state; step-only outcomes are not full-problem accuracy.",
        }
        if is_continue:
            terminal = summary["terminal_outcomes"]
            scored = summary["terminal_scored_outcomes"]
            summary.update(
                accuracy=summary["correct_terminal_outcomes"] / scored if scored else None,
                answer_coverage=summary["outcomes_with_final_answer"] / terminal if terminal else None,
                total_action_charged_tokens=sum(o["action_charged_tokens"] for o in outcomes),
                total_finish_charged_tokens=sum(o["finish_charged_tokens"] for o in outcomes),
                mean_delta_charged_tokens=summary["total_delta_charged_tokens"] / len(outcomes),
                total_generation_seconds=sum(o["latency_sec"] for o in outcomes),
            )
        json.dump(summary, handles["summary"], indent=2, ensure_ascii=False)
        handles["summary"].write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
