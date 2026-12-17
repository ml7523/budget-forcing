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

from .data import (DATA_PATH, SHA256, SOURCE, load_math500,
                   load_shared_baseline, select_rows)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Original-problem single/BF/Continue experiments")
    p.add_argument("--check-data", action="store_true", help="Validate dataset without loading a model")
    p.add_argument("--dataset-dir", type=Path,
                   help="Fixed shared_baseline_train200_v1 directory (default: MATH-500)")
    p.add_argument("--method", choices=["single", "bf", "continue"])
    p.add_argument("--model", help="Explicit HF model ID, e.g. Qwen/Qwen3-14B")
    p.add_argument("--sc-repo", type=Path, help="self_consistency repository or CACTest submodule with the shared v5 scorer")
    p.add_argument("--revision", help="HF model commit/revision; recorded in manifest")
    p.add_argument("--quantization", choices=["none", "bnb4"], default="none")
    p.add_argument("--bnb-quant-type", choices=["nf4", "fp4"], default="nf4")
    p.add_argument("--bnb-double-quant", action="store_true")
    p.add_argument("--prompt-file", type=Path, help="UTF-8 template with one {question} placeholder")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--num-problems", type=int, default=5)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--think-limit", type=int, default=1536)
    p.add_argument("--max-waits", type=int, default=3)
    p.add_argument("--wait-text", choices=["Wait", " Wait"], default="Wait",
                   help="Text inserted after rejecting a thinking end; the archived pilot used ' Wait'")
    p.add_argument("--prefix-tokens", type=int, default=512)
    p.add_argument("--action-tokens", type=int, default=512)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, help="New or resumable output directory")
    args = p.parse_args(argv)
    if not args.check_data and (not args.method or not args.output or
                                (not args.model and not args.dataset_dir)):
        p.error("--method and --output are required; --model is also required for MATH-500")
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
    early = [record["early_completion"] for record in records
             if record.get("early_completion") is not None]
    done = records
    totals = {
        "completed_problems": len(done),
        "actual_model_generated_tokens_all_calls": sum(r["actual_model_generated_tokens"] for r in done),
        "actual_input_tokens_processed_all_calls": sum(r["actual_input_tokens_processed"] for r in done),
        "skipped_without_unfinished_state": sum(
            not r["results"] and r.get("early_completion") is None for r in done),
        "scored_rollouts": len(results),
    }
    if any(record.get("continue_state") is not None for record in records):
        totals.update({
            "accuracy_scope": "eligible_counterfactual_rollouts_only",
            "eligible_state_count": sum(
                record["continue_state"]["eligible_for_counterfactual"]
                for record in records if record.get("continue_state") is not None),
            "ineligible_state_count": len(early),
            "early_completed_problems": len(early),
            "early_completion_correct": sum(result["correct"] for result in early),
            "early_completion_accuracy": (mean(result["correct"] for result in early)
                                          if early else None),
            "actual_model_seconds_all_calls": sum(
                record.get("actual_model_seconds", 0) for record in records),
            "counterfactual_rollouts_are_not_per_problem_predictions": True,
        })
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
        "total_wait_interventions": sum(r["wait_interventions"] for r in results),
        "rollouts_with_wait": sum(r["wait_interventions"] > 0 for r in results),
        "wait_intervention_distribution": {
            str(n): sum(r["wait_interventions"] == n for r in results)
            for n in sorted({r["wait_interventions"] for r in results})},
        "missing_think_start_count": sum(r["finish_reason"] == "missing_think_start" for r in results),
        "mean_charged_tokens_per_rollout": mean(r["charged_tokens"] for r in results),
        "mean_input_tokens_processed_per_rollout": mean(r["input_tokens_processed"] for r in results),
        "mean_seconds_per_rollout_including_shared_prefix": mean(r["seconds"] for r in results),
        "finish_reasons": {reason: sum(r["finish_reason"] == reason for r in results)
                           for reason in sorted({r["finish_reason"] for r in results})},
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    shared = load_shared_baseline(args.dataset_dir) if args.dataset_dir else None
    rows = shared.rows if shared else load_math500()
    dataset_path = shared.directory / "problems.jsonl" if shared else DATA_PATH
    dataset_hash = shared.sha256 if shared else SHA256
    dataset_source = shared.protocol["format_version"] if shared else SOURCE
    if args.check_data:
        print(json.dumps({"path": str(dataset_path), "rows": len(rows),
                          "sha256": dataset_hash, "source": dataset_source,
                          "file_hashes": shared.file_hashes if shared else None}, indent=2))
        return 0
    if shared:
        protocol = shared.protocol
        args.model = args.model or protocol["model"]
        args.revision = args.revision or protocol["model_revision"]
        if (args.model != protocol["model"] or
                args.revision != protocol["model_revision"] or
                args.quantization != protocol["quantization"] or
                args.seed != protocol["seed"] or
                args.budget not in protocol["budgets"] or
                protocol["dtype"] != "bfloat16" or
                protocol["enable_thinking"] is not True or
                (protocol["temperature"], protocol["top_p"], protocol["top_k"]) !=
                (0.6, 0.95, 20)):
            raise ValueError("Run settings differ from the fixed shared baseline protocol")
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
    default_template = (shared.directory / "prompt.txt" if shared else
                        Path(__file__).resolve().parents[1] / "prompt.txt")
    template_path = args.prompt_file or default_template
    template_bytes = template_path.read_bytes()
    if shared and hashlib.sha256(template_bytes).hexdigest() != shared.protocol["prompt_sha256"]:
        raise ValueError("Prompt file differs from the fixed shared baseline protocol")
    template = template_bytes.decode("utf-8")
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
        "k": args.k, "seed": args.seed, "dataset_sha256": dataset_hash,
        "dataset_source": dataset_source,
        "dataset_file_hashes": shared.file_hashes if shared else None,
        "dataset_protocol": shared.protocol if shared else None,
        "scorer": scorer.EVALUATION_VERSION,
        "sc_repo_commit": sc_commit,
        "scorer_source_sha256": sc_hashes,
        "timing_scope": "sum of model.generate calls; excludes model load, parsing and control overhead",
        "wait_text": args.wait_text,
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
    from .methods import (budget_forcing, collect_reasoning_state,
                          complete_early_state, continue_from_state, single)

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
    # Verify every selected prompt against the dataset's exact tokenizer IDs
    # before any model generation, so a tokenizer mismatch cannot yield a
    # partially completed 200-problem run.
    prompt_infos = {}
    for index, item in selected:
        prompt_infos[index] = backend.prompt_info(item["problem"])
        if shared and prompt_infos[index]["ids"] != item["prompt_ids"]:
            raise ValueError(f"Prompt token IDs differ from shared baseline at row {index} ({item['unique_id']})")
    with results_path.open("a", encoding="utf-8") as f:
        for index, item in selected:
            if index in completed:
                continue
            prompt_info = prompt_infos[index]
            prompt = prompt_info["ids"]
            problem_seed = (args.seed + index) % (2**32)
            if args.method == "single":
                outputs = [single(backend, prompt, args.budget, problem_seed)]
                state = None
                early_output = None
            elif args.method == "bf":
                outputs = [budget_forcing(backend, prompt, args.budget,
                                          args.think_limit, problem_seed, args.max_waits,
                                          args.wait_text)]
                state = None
                early_output = None
            else:
                state = collect_reasoning_state(backend, prompt,
                                                args.prefix_tokens, problem_seed)
                outputs = continue_from_state(backend, state, args.budget,
                                              args.action_tokens, problem_seed, args.k)
                early_output = (None if state["eligible_for_counterfactual"] else
                                complete_early_state(backend, state, args.budget,
                                                     problem_seed))
            scored_outputs = []
            early_scored = None
            targets = [(rollout, result, "counterfactual")
                       for rollout, result in enumerate(outputs)]
            if early_output is not None:
                targets.append((-1, early_output, "early_completion"))
            for rollout, result, role in targets:
                # SC grades the raw decoded response after confirming that
                # thinking ended. Preserve </think> so the shared extractor
                # cannot accidentally read a label from the reasoning text.
                scorable_response = (backend.decode(result.output_ids)
                                     if result.final_text is not None else None)
                score = score_final(item["answer"], scorable_response,
                                    question=item["problem"], sc_repo=sc_repo)
                scored = {
                    "index": index, "unique_id": item["unique_id"],
                    "problem": item["problem"], "gold": item["answer"].strip(),
                    "problem_seed": problem_seed, "rollout": rollout,
                    "result_role": role if state is not None else "baseline",
                    "state_sha256": state["state_sha256"] if state else None,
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
                }
                if role == "early_completion":
                    early_scored = scored
                else:
                    scored_outputs.append(scored)
            physical_outputs = outputs + ([early_output] if early_output is not None else [])
            actual_generated = (len(state["prefix_ids"]) + sum(
                r.generated_tokens - len(state["prefix_ids"]) for r in physical_outputs
            ) if state is not None else sum(r.generated_tokens for r in physical_outputs))
            actual_input = (len(prompt) + sum(
                r.input_tokens_processed - len(prompt) for r in physical_outputs
            ) if state is not None else sum(r.input_tokens_processed for r in physical_outputs))
            actual_seconds = (state["prefix_seconds"] + sum(
                r.seconds - state["prefix_seconds"] for r in physical_outputs
            ) if state is not None else sum(r.seconds for r in physical_outputs))
            # One durable JSONL line per problem: resume cannot duplicate a
            # partially completed collection of K rollouts.
            _append(f, {"index": index, "unique_id": item["unique_id"],
                        "continue_state": state, "results": scored_outputs,
                        "early_completion": early_scored,
                        "actual_model_generated_tokens": actual_generated,
                        "actual_input_tokens_processed": actual_input,
                        "actual_model_seconds": actual_seconds})
            print(f"{index}: {len(outputs)} rollout(s)", flush=True)
            _write_json(output / "summary.json", _summarize(results_path))
    # Also repair a missing/stale summary after a fully written JSONL line.
    _write_json(output / "summary.json", _summarize(results_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
