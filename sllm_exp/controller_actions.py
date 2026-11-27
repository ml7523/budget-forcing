"""Token-exact Continue and Budget Forcing actions for shared states."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

from .backend import HFBackend
from .scoring import load_shared_scorer, resolve_sc_repo

CONTINUE_FINISH_DEFAULTS = {
    "force_text": "</think>\n\n",
    "answer_max_tokens": 1024,
}
CONTINUE_FORMAT = "chen-outcome-v1"
CONTINUE_POLICY = "fill_action_budget_suppress_think_end_and_eos"
STATE_METADATA = (
    "question", "enable_thinking", "has_thinking_end", "model_name", "model_revision",
    "tokenizer_fingerprint", "generation_signature", "quantization",
    "temperature", "top_p", "top_k",
)


def _action_backend(backend):
    """Accept the native BF backend or reuse an already loaded SC backend."""
    return backend if callable(getattr(backend, "generate", None)) else HFBackend.from_backend(backend)


def _options(protocol=None, *, temperature=None, top_p=None, top_k=None):
    if protocol is not None and not isinstance(protocol, Mapping):
        raise ValueError("protocol must be a mapping")
    options = dict(protocol or {})
    options.update({key: value for key, value in
                    (("temperature", temperature), ("top_p", top_p), ("top_k", top_k))
                    if value is not None})
    return options


def _action_sampling(protocol):
    # Match branch_action defaults; prefix-generation settings are independent.
    return _sampling({}, {"temperature": 0.7, "top_p": 0.9, "top_k": 20, **protocol})


def _transition(state, backend, prompt, prefix, total, spent):
    return {
        **{key: state[key] for key in STATE_METADATA if key in state},
        "state_id": _digest([prompt, prefix, total, spent]),
        "parent_state_id": state["state_id"], "problem_id": state["problem_id"],
        "prompt_ids": list(prompt), "prefix_ids": list(prefix),
        "total_budget": total, "spent_tokens": spent, "remaining_tokens": total - spent,
        "has_thinking_end": backend.think_end_id in prefix,
    }


def _seed(seed: int) -> int:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a 32-bit nonnegative integer")
    return seed


def _state(state: Mapping, backend) -> tuple[list[int], list[int], int, int]:
    for key in ("state_id", "problem_id", "prompt_ids", "prefix_ids",
                "total_budget", "spent_tokens"):
        if key not in state:
            raise ValueError(f"Missing shared-state field: {key}")
    if not isinstance(state["state_id"], str) or not state["state_id"]:
        raise ValueError("state_id must be a nonempty string")
    if (not isinstance(state["problem_id"], (str, int)) or
            isinstance(state["problem_id"], bool)):
        raise ValueError("problem_id must be a string or integer")
    prompt, prefix = state["prompt_ids"], state["prefix_ids"]
    if (not isinstance(prompt, (list, tuple)) or not prompt or
            not isinstance(prefix, (list, tuple)) or
            any(type(token) is not int or token < 0 for token in (*prompt, *prefix))):
        raise ValueError("prompt_ids and prefix_ids must contain exact nonnegative token IDs")
    total, spent = state["total_budget"], state["spent_tokens"]
    if (type(total) is not int or type(spent) is not int or total < 1 or
            not 0 <= len(prefix) <= spent <= total):
        raise ValueError("Invalid state budget accounting")
    if "remaining_tokens" in state and (type(state["remaining_tokens"]) is not int or
                                         state["remaining_tokens"] != total - spent):
        raise ValueError("Shared-state remaining_tokens disagrees with total_budget - spent_tokens")
    for key, accessor in (
        ("model_name", lambda: backend.model_name),
        ("quantization", lambda: backend.quantization),
        ("model_revision", lambda: backend.model_revision()),
        ("tokenizer_fingerprint", lambda: backend.tokenizer_fingerprint()),
        ("generation_signature", lambda: backend.generation_signature()),
        ("enable_thinking", lambda: backend.enable_thinking),
    ):
        if key in state:
            try:
                actual = accessor()
            except AttributeError as exc:
                raise ValueError(f"Backend cannot verify shared-state {key}") from exc
            if state[key] != actual:
                raise ValueError(f"Shared-state {key} does not match backend")
    if "has_thinking_end" in state:
        if type(state["has_thinking_end"]) is not bool or state["has_thinking_end"] != (backend.think_end_id in prefix):
            raise ValueError("Shared-state has_thinking_end disagrees with prefix_ids")
    return list(prompt), list(prefix), total, spent


def _sampling(state: Mapping, protocol: Mapping) -> dict:
    sampling = {key: protocol.get(key, state.get(key, default)) for key, default in
                (("temperature", 0.6), ("top_p", 0.95), ("top_k", 20))}
    if (type(sampling["temperature"]) not in (int, float) or
            not math.isfinite(sampling["temperature"]) or sampling["temperature"] <= 0 or
            type(sampling["top_p"]) not in (int, float) or
            not math.isfinite(sampling["top_p"]) or not 0 < sampling["top_p"] <= 1 or
            type(sampling["top_k"]) is not int or sampling["top_k"] < 0):
        raise ValueError("Invalid sampling parameters")
    return sampling


def _allocation(action_budget: int, total: int, spent: int) -> int:
    if type(action_budget) is not int or action_budget < 1:
        raise ValueError("action_budget must be a positive integer")
    return min(action_budget, total - spent)


def _generate(backend, context: list[int], limit: int, seed: int,
              sampling: dict, *, stop_on_think_end: bool = False,
              suppress_tokens: tuple[int, ...] = ()):
    if suppress_tokens:
        sampling = {**sampling, "suppress_tokens": suppress_tokens}
    chunk = backend.generate(context, limit, seed, stop_on_think_end=stop_on_think_end,
                             **sampling)
    ids = chunk.ids
    if (not isinstance(ids, list) or not 0 < len(ids) <= limit or
            any(type(token) is not int or token < 0 for token in ids) or
            chunk.reason not in {"length", "eos", "think_end"} or
            (chunk.reason == "think_end" and
             (not stop_on_think_end or ids[-1] != backend.think_end_id)) or
            (chunk.reason == "eos" and ids[-1] not in backend.eos_ids)):
        raise ValueError("Backend returned an invalid generation chunk")
    return chunk


def _digest(parts) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def continue_protocol(backend, protocol: Mapping) -> tuple[dict, list[int]]:
    settings = {key: protocol.get(key, default) for key, default in CONTINUE_FINISH_DEFAULTS.items()}
    force_text = settings["force_text"]
    if not isinstance(force_text, str):
        raise ValueError("force_text must be text that closes thinking")
    force_ids = backend.encode(force_text)
    if not force_ids or force_ids[0] != backend.think_end_id or set(force_ids) & backend.eos_ids:
        raise ValueError("force_text must begin with </think> and contain no EOS")
    answer_max = settings["answer_max_tokens"]
    if type(answer_max) is not int or answer_max < 1:
        raise ValueError("answer_max_tokens must be a positive integer")
    settings["continue_policy"] = CONTINUE_POLICY
    settings["suppressed_token_ids"] = sorted({backend.think_end_id} | backend.eos_ids)
    settings["answer_seed_offset"] = 100000
    return settings, force_ids


def _answer(backend, prefix: list[int], question: str, scorer) -> str | None:
    if backend.think_end_id not in prefix:
        return None
    text = getattr(backend, "decode_clean", backend.decode)(
        prefix[prefix.index(backend.think_end_id) + 1:]
    ).replace("<|im_end|>", "")
    candidate = scorer.extract_math_answer(text)
    return scorer.math_majority_vote([candidate], question=question)


def _base(state: Mapping, action: str, spent: int, allocation: int, scorer,
          *, requested_budget: int, seed: int, finish: bool) -> dict:
    return {"state_id": state["state_id"], "problem_id": state["problem_id"],
            "action": action, "status": "ok", "done": False,
            "final_answer": None, "finish_reason": None,
            "delta_generated_tokens": 0, "delta_inserted_tokens": 0,
            "delta_charged_tokens": 0, "total_charged_tokens": spent,
            "total_budget": state["total_budget"],
            "spent_tokens_before_action": spent,
            "remaining_tokens_before_action": state["total_budget"] - spent,
            "remaining_tokens_after_action": state["total_budget"] - spent,
            "remaining_tokens_after_rollout": state["total_budget"] - spent,
            "requested_action_budget": requested_budget, "allocated_action_budget": allocation,
            "seed": seed, "finish": "answer_now" if finish else "step_only",
            "intermediate": None, "next_state": None, "traces": [], "events": [],
            "latency_sec": 0.0, "evaluation_version": scorer.EVALUATION_VERSION}


def _finish_step(outcome: dict, backend, prefix: list[int], total: int,
                 question: str, scorer) -> dict:
    outcome["delta_charged_tokens"] = (outcome["delta_generated_tokens"] +
                                       outcome["delta_inserted_tokens"])
    outcome["total_charged_tokens"] += outcome["delta_charged_tokens"]
    if outcome["total_charged_tokens"] > total:
        raise ValueError("Action exceeded total token budget")
    outcome["remaining_tokens_after_action"] = total - outcome["total_charged_tokens"]
    outcome["remaining_tokens_after_rollout"] = outcome["remaining_tokens_after_action"]
    answer = _answer(backend, prefix, question, scorer)
    outcome["final_answer"] = answer
    if answer is not None:
        outcome.update(done=True, finish_reason="answer_found")
    elif outcome["total_charged_tokens"] == total:
        outcome.update(done=True, finish_reason="budget_exhausted")
    else:
        outcome["finish_reason"] = "action_step_complete"
    return outcome


def _trace(backend, prefix: list[int], generated: list[int], *, phase: str,
           reason: str, input_tokens: int, inserted: list[int] | None = None,
           scorer=None, question="") -> dict:
    inserted = inserted or []
    return {"phase": phase, "generated_ids": list(generated),
            "inserted_ids": list(inserted), "prefix_ids": list(prefix),
            "raw_response": backend.decode(prefix), "finish_reason": reason,
            "has_thinking_end": backend.think_end_id in prefix,
            "has_eos": any(token in backend.eos_ids for token in prefix),
            "candidate_answer": _answer(backend, prefix, question, scorer) if scorer else None,
            "delta_generated_tokens": len(generated),
            "delta_inserted_tokens": len(inserted),
            "delta_charged_tokens": len(generated) + len(inserted),
            "input_tokens": input_tokens}


def _continue_trace(backend, prefix, generated, *, phase, reason, input_tokens,
                    inserted=None, scorer=None, question=""):
    inserted = inserted or []
    trace = _trace(backend, prefix, generated, phase=phase, reason=reason,
                   input_tokens=input_tokens, inserted=inserted, scorer=scorer, question=question)
    # Retain the phase aliases used by earlier Continue exports.
    trace.update(token_ids=list(inserted or generated), reason=reason,
                 input_len=input_tokens, charged=True)
    return trace


def continue_action(state: Mapping, backend, *, action_budget: int, seed: int = 43,
                    temperature=None, top_p=None, top_k=None,
                    protocol: Mapping | None = None, sc_repo: Path | None = None,
                    finish: bool = False) -> dict:
    """Spend the allocated thinking tokens and optionally answer immediately."""
    _seed(seed)
    if type(finish) is not bool:
        raise ValueError("finish must be boolean")
    backend = _action_backend(backend)
    protocol = _options(protocol, temperature=temperature, top_p=top_p, top_k=top_k)
    prompt, prefix, total, spent = _state(state, backend)
    sampling = _action_sampling(protocol)
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    suppressed = tuple(sorted({backend.think_end_id} | backend.eos_ids))
    settings, force_ids = (continue_protocol(backend, protocol) if finish else
                          ({"continue_policy": CONTINUE_POLICY,
                            "suppressed_token_ids": list(suppressed)}, []))
    allocation = _allocation(action_budget, total, spent)
    outcome = _base(state, "continue", spent, allocation, scorer,
                    requested_budget=action_budget, seed=seed, finish=finish)
    finish_mode = "answer_now" if finish else "step_only"
    protocol_hash = _digest({**settings, **sampling, "action_budget": action_budget,
                             "force_token_ids": force_ids})[:16]
    outcome.update(
        outcome_id=_digest([state["state_id"], "continue", seed, finish_mode, protocol_hash])[:24],
        seed=seed, finish=finish_mode, protocol_hash=protocol_hash, format=CONTINUE_FORMAT,
        intermediate=None, final_text=None, raw_answer_text=None,
        answer_extracted=False, answer_generation_reason=None,
        action_generated_tokens=0, action_charged_tokens=0,
        finish_generated_tokens=0, finish_inserted_tokens=0, finish_charged_tokens=0,
    )
    prefix_closed = any(token in suppressed for token in prefix)
    if not allocation or prefix_closed:
        outcome.update(status="infeasible", done=spent == total,
                       finish_reason="budget_exhausted" if not allocation else "prefix_ended")
        return outcome
    chunk = _generate(backend, prompt + prefix, allocation, seed, sampling,
                      suppress_tokens=suppressed)
    generated = len(chunk.ids)
    if chunk.reason != "length" or generated != allocation or set(chunk.ids).intersection(suppressed):
        raise ValueError("Continue backend did not fill the action budget with thinking tokens")
    prefix.extend(chunk.ids)
    spent_after_action = spent + generated
    remaining = total - spent_after_action
    intermediate = _transition(state, backend, prompt, prefix, total, spent_after_action)
    outcome.update(
        intermediate=intermediate, next_state=intermediate if remaining else None,
        done=remaining == 0,
        finish_reason="action_step_complete" if remaining else "budget_exhausted",
        action_generated_tokens=generated, action_charged_tokens=generated,
        delta_generated_tokens=generated, delta_charged_tokens=generated,
        total_charged_tokens=spent_after_action, remaining_tokens_after_action=remaining,
        remaining_tokens_after_rollout=remaining, latency_sec=chunk.seconds,
    )
    outcome["traces"].append(_continue_trace(
        backend, prefix, chunk.ids, phase="action", reason=chunk.reason,
        input_tokens=len(prompt) + len(prefix) - generated,
        scorer=scorer, question=state.get("question", "")))
    if not finish or outcome["done"]:
        return outcome
    return _finish_continue(backend, outcome, settings, force_ids, sampling, scorer)


def _finish_continue(backend, outcome: dict, settings: dict, force_ids: list[int],
                     sampling: dict, scorer) -> dict:
    state = outcome["intermediate"]
    if state["remaining_tokens"] <= len(force_ids):
        outcome["finish_status"] = "insufficient_budget"
        return outcome
    context = state["prompt_ids"] + state["prefix_ids"] + force_ids
    inserted = len(force_ids)
    limit = min(settings["answer_max_tokens"], state["remaining_tokens"] - inserted)
    seed = (outcome["seed"] + settings["answer_seed_offset"]) % 2**32
    answer = _generate(backend, context, limit, seed, sampling)
    generated = len(answer.ids)
    charged = inserted + generated
    total_charged = state["spent_tokens"] + charged
    if total_charged > state["total_budget"]:
        raise ValueError("Continue rollout exceeded total token budget")
    final_text = getattr(backend, "decode_clean", backend.decode)(answer.ids)
    candidate = scorer.extract_math_answer(final_text) if final_text.strip() else None
    final_answer = scorer.math_majority_vote([candidate], question=state.get("question", ""))
    outcome.update(
        done=True, next_state=None,
        finish_reason="forced_answer_truncated" if answer.reason == "length" else "forced_answer",
        final_text=final_text, raw_answer_text=backend.decode(answer.ids),
        final_answer=final_answer, answer_extracted=final_answer is not None,
        answer_generation_reason=answer.reason, finish_generated_tokens=generated,
        finish_inserted_tokens=inserted, finish_charged_tokens=charged,
        delta_generated_tokens=outcome["action_generated_tokens"] + generated,
        delta_inserted_tokens=inserted, delta_charged_tokens=outcome["action_charged_tokens"] + charged,
        total_charged_tokens=total_charged, remaining_tokens_after_rollout=state["total_budget"] - total_charged,
        latency_sec=outcome["latency_sec"] + answer.seconds,
    )
    outcome["traces"].extend([
        _continue_trace(backend, state["prefix_ids"] + force_ids, [],
                        phase="forced_insert", reason="forced_think_end",
                        input_tokens=len(context) - inserted, inserted=force_ids,
                        scorer=scorer, question=state.get("question", "")),
        _continue_trace(backend, state["prefix_ids"] + force_ids + answer.ids, answer.ids,
                        phase="answer", reason=answer.reason, input_tokens=len(context),
                        scorer=scorer, question=state.get("question", "")),
    ])
    return outcome


def budget_forcing_action(state: Mapping, backend, *, action_budget: int, seed: int = 43,
                          temperature=None, top_p=None, top_k=None, finish: bool = False,
                          max_waits: int = 1, protocol: Mapping | None = None,
                          sc_repo: Path | None = None) -> dict:
    """Spend at most one action allocation on reasoning, Wait and/or </think>.

    The rejected closing token is charged but excluded from the retained prefix.
    The common finisher, when requested, generates the answer after this step.
    """
    _seed(seed)
    if type(finish) is not bool:
        raise ValueError("finish must be boolean")
    backend = _action_backend(backend)
    if type(max_waits) is not int or max_waits < 0:
        raise ValueError("max_waits must be a nonnegative integer")
    protocol = _options(protocol, temperature=temperature, top_p=top_p, top_k=top_k)
    prompt, prefix, total, spent = _state(state, backend)
    sampling = _action_sampling(protocol)
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    allocation = _allocation(action_budget, total, spent)
    outcome = _base(state, "budget_forcing", spent, allocation, scorer,
                    requested_budget=action_budget, seed=seed, finish=finish)
    if not allocation or any(token in backend.eos_ids for token in prefix):
        outcome.update(status="infeasible", done=not allocation,
                       finish_reason="budget_exhausted" if not allocation else "prefix_ended")
        return outcome
    original = list(prefix)
    generated: list[int] = []
    inserted: list[int] = []
    waits = 0
    ended = False
    reason = "length"
    if backend.think_end_id not in prefix:
        wait_ids = backend.encode(" Wait")
        if not wait_ids:
            raise ValueError("Wait tokenization is empty")
        while allocation - len(generated) - len(inserted) > 1:
            limit = allocation - len(generated) - len(inserted) - 1
            context = prompt + prefix
            chunk = _generate(backend, context, limit, (seed + waits) % 2**32,
                              sampling, stop_on_think_end=True)
            generated.extend(chunk.ids)
            outcome["latency_sec"] += chunk.seconds
            outcome["events"].append({"phase": "thinking", "generated_ids": chunk.ids,
                                      "finish_reason": chunk.reason, "input_tokens": len(context)})
            if (backend.think_start_id not in original and
                    backend.think_start_id not in prefix and
                    backend.think_start_id not in chunk.ids):
                prefix.extend(chunk.ids)
                outcome["events"].append({"phase": "protocol", "reason": "missing_think_start"})
                reason = "missing_think_start"
                ended = True
                break
            if chunk.reason == "think_end":
                available = allocation - len(generated) - len(inserted)
                if waits < max_waits and available > len(wait_ids) + 1:
                    prefix.extend(chunk.ids[:-1])
                    prefix.extend(wait_ids)
                    inserted.extend(wait_ids)
                    waits += 1
                    outcome["events"].append({"phase": "wait", "inserted_ids": list(wait_ids),
                                              "rejected_id": backend.think_end_id})
                    continue
                prefix.extend(chunk.ids)
                reason = "natural_think_end"
                break
            prefix.extend(chunk.ids)
            reason = chunk.reason
            if chunk.reason == "eos":
                ended = True
            break
        if not ended and backend.think_end_id not in prefix:
            if backend.think_start_id not in prefix:
                reason = "missing_think_start"
                ended = True
            else:
                prefix.append(backend.think_end_id)
                inserted.append(backend.think_end_id)
                outcome["events"].append({"phase": "force_end",
                                          "inserted_ids": [backend.think_end_id]})
                reason = "forced_think_end"
    else:
        context = prompt + prefix
        chunk = _generate(backend, context, allocation, seed, sampling)
        generated.extend(chunk.ids)
        prefix.extend(chunk.ids)
        outcome["latency_sec"] += chunk.seconds
        reason = chunk.reason
        ended = chunk.reason == "eos"
        outcome["events"].append({"phase": "answer", "generated_ids": chunk.ids,
                                  "finish_reason": chunk.reason, "input_tokens": len(context)})
    outcome["delta_generated_tokens"] = len(generated)
    outcome["delta_inserted_tokens"] = len(inserted)
    outcome["traces"].append(_trace(backend, prefix, generated, phase="budget_forcing_action",
                                    reason=reason, input_tokens=len(prompt) + len(original),
                                    inserted=inserted, scorer=scorer,
                                    question=state.get("question", "")))
    result = _finish_step(outcome, backend, prefix, total, state.get("question", ""),
                          scorer)
    if reason == "missing_think_start":
        result.update(done=True, final_answer=None, finish_reason=reason)
    transition = _transition(state, backend, prompt, prefix, total, result["total_charged_tokens"])
    result["intermediate"] = transition
    if not result["done"] and not any(token in backend.eos_ids for token in prefix):
        result["next_state"] = transition
    if finish and not result["done"]:
        return _finish_bf(state, backend, result, sampling, scorer)
    return result


def run_action(state: Mapping, backend, *, action: str, action_budget: int | None = None,
               seed: int = 43, temperature=None, top_p=None, top_k=None,
               finish: bool | None = None, max_waits: int | None = None,
               protocol: Mapping | None = None, sc_repo: Path | None = None) -> dict:
    """Dispatch a Branch-style state-first action; finishing is opt-in.

    The earlier backend-first/protocol call is accepted for existing callers.
    Explicit flat options override the legacy protocol mapping.
    """
    if not isinstance(state, Mapping) and isinstance(backend, Mapping):
        state, backend = backend, state
    protocol = _options(protocol, temperature=temperature, top_p=top_p, top_k=top_k)
    budget = action_budget if action_budget is not None else protocol.get("action_budget")
    if budget is None:
        raise ValueError("action_budget is required")
    finishing = protocol.get("finish", False) if finish is None else finish
    if type(finishing) is not bool:
        raise ValueError("finish must be boolean")
    if action == "continue":
        return continue_action(state, backend, action_budget=budget,
                               seed=seed, protocol=protocol, sc_repo=sc_repo,
                               finish=finishing)
    elif action in {"budget_forcing", "bf"}:
        return budget_forcing_action(
            state, backend, action_budget=budget, seed=seed, finish=finishing,
            max_waits=protocol.get("max_waits", 1) if max_waits is None else max_waits,
            protocol=protocol, sc_repo=sc_repo,
        )
    else:
        raise ValueError(f"Unsupported action: {action}")


def _finish_bf(state, backend, outcome, sampling, scorer):
    prompt, _, total, _ = _state(state, backend)
    prefix = outcome["traces"][-1]["prefix_ids"]
    if any(token in backend.eos_ids for token in prefix):
        outcome.update(done=True, finish_reason="eos_without_answer", next_state=None)
        return outcome
    remaining = total - outcome["total_charged_tokens"]
    if remaining < 1:
        return outcome
    chunk = _generate(backend, prompt + prefix, remaining, (outcome["seed"] + 100000) % 2**32,
                      sampling)
    prefix = prefix + chunk.ids
    outcome["delta_generated_tokens"] += len(chunk.ids)
    outcome["delta_charged_tokens"] += len(chunk.ids)
    outcome["total_charged_tokens"] += len(chunk.ids)
    outcome["remaining_tokens_after_rollout"] = total - outcome["total_charged_tokens"]
    outcome["latency_sec"] += chunk.seconds
    outcome["traces"].append(_trace(backend, prefix, chunk.ids, phase="common_finish",
                                    reason=chunk.reason, input_tokens=len(prompt) + len(prefix) - len(chunk.ids),
                                    scorer=scorer, question=state.get("question", "")))
    outcome["final_answer"] = _answer(backend, prefix, state.get("question", ""), scorer)
    outcome["done"] = True
    outcome["next_state"] = None
    outcome["finish_reason"] = ("answer_found" if outcome["final_answer"] is not None else
                                "eos_without_answer" if chunk.reason == "eos" else
                                "budget_exhausted")
    assert outcome["delta_charged_tokens"] == (outcome["delta_generated_tokens"] +
                                                outcome["delta_inserted_tokens"])
    assert outcome["total_charged_tokens"] <= total
    return outcome
