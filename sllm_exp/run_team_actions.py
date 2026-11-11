"""Run natural, AR-finished, or resumable Continue on saved team states."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .controller_actions import _state
from .run_shared_states import load_states
from .team_actions import (ActionProtocol, METHOD_VERSION, run_action,
                           run_continue_step, run_natural_continue)


def main(argv=None, *, backend_factory=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["natural", "terminal", "step"],
                        default="natural")
    parser.add_argument("--finish", choices=["answer_now", "think_to_budget"],
                        help="Terminal mode only; defaults to answer_now")
    parser.add_argument("--model-name", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision", default="40c069824f4251a91eefaf281ebe4c544efd3e18")
    parser.add_argument("--quantization", choices=["none", "bnb4"], default="none")
    parser.add_argument("--delta", type=int, default=512)
    parser.add_argument("--finish-reserve", type=int, default=512)
    parser.add_argument("--answer-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--max-states", type=int)
    args = parser.parse_args(argv)
    if args.mode != "terminal" and args.finish is not None:
        parser.error("--finish applies only to --mode terminal")
    selected_finish = args.finish or "answer_now"
    try:
        protocol = ActionProtocol(delta=args.delta, finish_reserve=args.finish_reserve,
                                  answer_max_tokens=args.answer_max_tokens,
                                  temperature=args.temperature, top_p=args.top_p,
                                  top_k=args.top_k)
        if args.max_states is not None and args.max_states < 1:
            raise ValueError("max-states must be positive")
        if not args.seeds or any(type(seed) is not int or seed < 0 or seed >= 2**32
                                 for seed in args.seeds):
            raise ValueError("seeds must be 32-bit nonnegative integers")
        with args.states.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if any(key in row for key in ("gold", "gold_answer", "answer", "correct")):
                    raise ValueError(f"Line {line_number}: gold must stay outside action states")
        states, _, source_hash = load_states(args.states, model_name=args.model_name,
                                             limit=args.max_states)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    manifest_path = args.output.with_suffix(".manifest.json")
    if (args.output.resolve() == manifest_path.resolve() or
            args.output.resolve() == args.states.resolve() or
            manifest_path.resolve() == args.states.resolve() or
            args.output.exists() or manifest_path.exists()):
        parser.error("Output and manifest must be new files separate from states")
    if backend_factory is None:
        from .backend import HFBackend
        backend_factory = HFBackend
    backend = backend_factory(args.model_name, revision=args.revision,
                              quantization=args.quantization)
    for row in states:
        _state(row, backend)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        for state in states:
            for seed in args.seeds:
                if args.mode == "natural":
                    result = run_natural_continue(backend, state, "continue", protocol, seed)
                elif args.mode == "terminal":
                    result = run_action(backend, state, "continue", protocol, seed,
                                        selected_finish)
                else:
                    result = run_continue_step(backend, state, "continue", protocol, seed)
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                print(f'{state["state_id"]} continue seed={seed} '
                      f'done={result["done"]} charged={result["delta_charged_tokens"]}',
                      flush=True)
    manifest = {"states_path": str(args.states.resolve()), "states_sha256": source_hash,
                "state_count": len(states), "action": "continue",
                "method_version": ("natural-uncontrolled-v1" if args.mode == "natural"
                                   else METHOD_VERSION),
                "mode": args.mode, "finish": selected_finish if args.mode == "terminal" else None,
                "seeds": args.seeds, "model_name": args.model_name,
                "model_revision": args.revision, "quantization": args.quantization,
                "protocol": protocol.to_dict(), "protocol_hash": protocol.hash(),
                "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest()}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
