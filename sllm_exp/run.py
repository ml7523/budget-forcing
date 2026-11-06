"""CLI: python -m sllm_exp.run --help"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
from statistics import mean
import sys
import time

from .data import DATA_PATH, SHA256, SOURCE, load_math500, select_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MATH-500 single/BF/Continue experiments")
    p.add_argument("--check-data", action="store_true", help="Validate dataset without loading a model")
    p.add_argument("--method", choices=["single", "bf", "continue"])
    p.add_argument("--model", help="Explicit HF model ID, e.g. Qwen/Qwen3-14B")
    p.add_argument("--sc-repo", type=Path, help="self_consistency repository or CACTest submodule with the shared v4 scorer")
    p.add_argument("--revision", help="HF model commit/revision; recorded in manifest")
    p.add_argument("--quantization", choices=["none", "bnb4"], default="none")
    p.add_argument("--bnb-quant-type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--bnb-double-quant", action="store_true")
    p.add_argument("--prompt-file", type=Path, help="UTF-8 template with one {question} placeholder")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--num-problems", type=int, default=5)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--think-limit", type=int, default=1536)
    p.add_argument("--max-waits", type=int, default=1)
    p.add_argument("--prefix-tokens", type=int, default=512)
    p.add_argument("--action-tokens", type=int, default=512)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, help="New or resumable output directory")
    args = p.parse_args(argv)
    if not args.check_data and not all((args.method, args.model, args.output)):
        p.error("--method, --model, and --output are required unless --check-data")
    return args


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _load_completed(path: Path) -> set[int]:
    if not path.exists():
        return set()
    done: set[int] = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL line {line_no}; inspect before resuming") from exc
        done.add(row["index"])
    return done


def _append(f, obj: dict) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def _summarize(path: Path) -> dict:
    records = [json.loads(line) for line in path.read_text().splitlines()]
    results = [result for record in records for result in record["results"]]
    done = records
    totals = {
        "completed_problems": len(done),
        "actual_model_generated_tokens_all_calls": sum(r["actual_model_generated_tokens"] for r in done),
        "actual_input_tokens_processed_all_calls": sum(r["actual_input_tokens_processed"] for r in done),
        "skipped_without_unfinished_state": sum(not r["results"] for r in done),
        "scored_rollouts": len(results),
    }
    if not results:
        return totals
    return {
        **totals,
        "correct": sum(r["correct"] for r in results),
        "accuracy": mean(r["correct"] for r in results),
        "answer_coverage": mean(r["has_answer"] for r in results),
        "abstention_rate": mean(not r["has_answer"] for r in results),
        "truncation_rate": mean(r["truncated"] for r in results),
        "forced_think_end_rate": mean(r["forced_think_end"] for r in results),
        "mean_wait_interventions": mean(r["wait_interventions"] for r in results),
        "missing_think_start_count": sum(r["finish_reason"] == "missing_think_start" for r in results),
        "mean_charged_tokens_per_rollout": mean(r["charged_tokens"] for r in results),
        "mean_input_tokens_processed_per_rollout": mean(r["input_tokens_processed"] for r in results),
        "mean_seconds_per_rollout_including_shared_prefix": mean(r["seconds"] for r in results),
        "finish_reasons": {reason: sum(r["finish_reason"] == reason for r in results)
                           for reason in sorted({r["finish_reason"] for r in results})},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = load_math500()
    if args.check_data:
        print(json.dumps({"path": str(DATA_PATH), "rows": len(rows), "sha256": SHA256,
                          "source": SOURCE}, indent=2))
        return 0
    selected = select_rows(rows, args.start_index, args.num_problems)
    from .scoring import load_shared_scorer, resolve_sc_repo, score_final
    sc_repo = resolve_sc_repo(args.sc_repo)
    scorer = load_shared_scorer(sc_repo)
    sc_hashes = {
        name: hashlib.sha256((sc_repo / name).read_bytes()).hexdigest()
        for name in ("src/evaluation/math500.py", "src/evaluation/normalization.py")
    }
    sc_commit_result = subprocess.run(
        ["git", "-C", str(sc_repo), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    sc_commit = sc_commit_result.stdout.strip() if sc_commit_result.returncode == 0 else None
    if args.budget < 3:
        raise ValueError("Budget too small")
    if args.method == "bf" and not 1 < args.think_limit < args.budget:
        raise ValueError("BF requires 1 < think-limit < budget")
    if args.method == "continue" and not (
        0 < args.prefix_tokens < args.budget and
        0 < args.action_tokens < args.budget - args.prefix_tokens and args.k >= 1
    ):
        raise ValueError("Continue requires prefix + action < budget and K >= 1")
    default_template = Path(__file__).resolve().parents[1] / "prompt.txt"
    template = (args.prompt_file or default_template).read_text(encoding="utf-8")
    # Fail before model download if template formatting is invalid.
    if template.count("{question}") != 1:
        raise ValueError("Prompt needs exactly one {question} placeholder")
    config = {
        "method": args.method, "model": args.model, "revision_requested": args.revision,
        "quantization": args.quantization, "bnb_quant_type": args.bnb_quant_type,
        "bnb_double_quant": args.bnb_double_quant, "compute_dtype": "bfloat16",
        "prompt_template": template, "start_index": args.start_index,
        "num_problems": args.num_problems, "budget": args.budget,
        "think_limit": args.think_limit, "max_waits": args.max_waits,
        "prefix_tokens": args.prefix_tokens, "action_tokens": args.action_tokens,
        "k": args.k, "seed": args.seed, "dataset_sha256": SHA256,
        "dataset_source": SOURCE,
        "scorer": scorer.EVALUATION_VERSION,
        "sc_repo_commit": sc_commit,
        "scorer_source_sha256": sc_hashes,
        "timing_scope": "sum of model.generate calls; excludes model load, parsing and control overhead",
        "wait_text": " Wait",
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    }
    project_root = Path(__file__).resolve().parents[1]
    tracked_sources = [
        "sllm_exp/backend.py", "sllm_exp/methods.py", "sllm_exp/scoring.py",
        "sllm_exp/run.py", "sllm_exp/data.py", "prompt.txt", "requirements.txt",
        "requirements-4bit.txt",
    ]
    config["source_sha256"] = {
        name: hashlib.sha256((project_root / name).read_bytes()).hexdigest()
        for name in tracked_sources
    }
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    results_path = output / "results.jsonl"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("config_hash") != config_hash:
            raise ValueError("Output directory contains a different experiment")
    else:
        if results_path.exists():
            raise ValueError("Results exist without manifest")
        _write_json(manifest_path, {"config_hash": config_hash, "config": config,
                                    "sc_repo_path": str(sc_repo),
                                    "created_unix": time.time()})
    completed = _load_completed(results_path)
    from .backend import HFBackend
    from .methods import budget_forcing, continue_rollouts, single

    backend = HFBackend(args.model, args.revision, template, args.quantization,
                        args.bnb_quant_type, args.bnb_double_quant)
    model_commit = (getattr(backend.model.config, "_commit_hash", None) or
                    backend.tokenizer.init_kwargs.get("_commit_hash"))
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("resolved_model_commit") and model_commit and
            manifest["resolved_model_commit"] != model_commit):
        raise ValueError("Resolved model commit changed; use a new output directory")
    manifest["resolved_model_commit"] = model_commit
    manifest["runtime"] = {name: version(name) for name in
                           ("torch", "transformers", "accelerate", "math-verify")}
    if args.quantization == "bnb4":
        manifest["runtime"]["bitsandbytes"] = version("bitsandbytes")
    manifest["device_map"] = {key: str(device) for key, device in
                              getattr(backend.model, "hf_device_map", {}).items()}
    manifest["gpu_names"] = [backend.torch.cuda.get_device_name(i)
                             for i in range(backend.torch.cuda.device_count())]
    _write_json(manifest_path, manifest)
    with results_path.open("a", encoding="utf-8") as f:
        for index, item in selected:
            if index in completed:
                continue
            prompt_info = backend.prompt_info(item["problem"])
            prompt = prompt_info["ids"]
            problem_seed = (args.seed + index) % (2**32)
            if args.method == "single":
                outputs = [single(backend, prompt, args.budget, problem_seed)]
                state = None
            elif args.method == "bf":
                outputs = [budget_forcing(backend, prompt, args.budget,
                                          args.think_limit, problem_seed, args.max_waits)]
                state = None
            else:
                state, outputs = continue_rollouts(
                    backend, prompt, args.budget, args.prefix_tokens,
                    args.action_tokens, problem_seed, args.k)
            scored_outputs = []
            for rollout, result in enumerate(outputs):
                # SC grades the full decoded response after confirming that
                # thinking ended. Use the same scorer input for BF; the
                # evaluator itself keeps only text after the last </think>.
                clean_decode = getattr(backend, "decode_clean", backend.decode)
                scorable_response = (clean_decode(result.output_ids)
                                     if result.final_text is not None else None)
                score = score_final(item["answer"], scorable_response,
                                    question=item["problem"], sc_repo=sc_repo)
                scored_outputs.append({
                    "index": index, "unique_id": item["unique_id"],
                    "problem": item["problem"], "gold": item["answer"].strip(),
                    "problem_seed": problem_seed, "rollout": rollout,
                    "model_commit": model_commit, "prompt_tokens": len(prompt),
                    "user_prompt": prompt_info["user_prompt"],
                    "chat_prompt": prompt_info["chat_prompt"],
                    "prompt_ids": prompt,
                    "raw_output": backend.decode(result.output_ids),
                    "final_channel_present": bool(result.final_text),
                    "truncated": result.finish_reason.endswith("length") or
                                 result.finish_reason == "budget_exhausted",
                    "forced_think_end": any(e["phase"] == "force_end" for e in result.events),
                    "wait_interventions": sum(e["phase"] == "wait" for e in result.events),
                    **result.as_json(), **score,
                })
            actual_generated = (len(state["prefix_ids"]) + sum(
                r.generated_tokens - len(state["prefix_ids"]) for r in outputs
            ) if state is not None else sum(r.generated_tokens for r in outputs))
            actual_input = (len(prompt) + sum(
                r.input_tokens_processed - len(prompt) for r in outputs
            ) if state is not None else sum(r.input_tokens_processed for r in outputs))
            # One durable JSONL line per problem: resume cannot duplicate a
            # partially completed collection of K rollouts.
            _append(f, {"index": index, "unique_id": item["unique_id"],
                        "continue_state": state, "results": scored_outputs,
                        "actual_model_generated_tokens": actual_generated,
                        "actual_input_tokens_processed": actual_input})
            print(f"{index}: {len(outputs)} rollout(s)", flush=True)
            _write_json(output / "summary.json", _summarize(results_path))
    # Also repair a missing/stale summary after a fully written JSONL line.
    _write_json(output / "summary.json", _summarize(results_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
