"""Token-exact Continue and Budget Forcing actions for shared states."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path

from .backend import HFBackend
from .common_policy import invoke_common_policy, policy_name, require_common_policy
from .scoring import load_shared_scorer, resolve_sc_repo

CONTINUE_FORMAT = "chen-outcome-v2"
CONTINUE_POLICY = "natural_continue_then_common_policy"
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
            "seed": seed, "finish": "common_policy" if finish else "step_only",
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
                    finish: bool = True, common_policy=None) -> dict:
    """Naturally continue up to the action cap, then call Inki's common policy.

    No thinking-end/EOS suppression, forced closing text or answer reserve is
    applied. ``finish=False`` exposes only the action stage for debugging.
    """
    _seed(seed)
    if type(finish) is not bool:
        raise ValueError("finish must be boolean")
    source_backend = backend
    backend = _action_backend(backend)
    protocol = _options(protocol, temperature=temperature, top_p=top_p, top_k=top_k)
    prompt, prefix, total, spent = _state(state, backend)
    sampling = _action_sampling(protocol)
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    allocation = _allocation(action_budget, total, spent)
    outcome = _base(state, "continue", spent, allocation, scorer,
                    requested_budget=action_budget, seed=seed, finish=finish)
    finish_mode = "common_policy" if finish else "step_only"
    common_name = policy_name(common_policy) if callable(common_policy) else None
    protocol_hash = _digest({"continue_policy": CONTINUE_POLICY, **sampling,
                             "action_budget": action_budget, "common_policy": common_name})[:16]
    outcome.update(
        outcome_id=_digest([state["state_id"], "continue", seed, finish_mode, protocol_hash])[:24],
        seed=seed, finish=finish_mode, protocol_hash=protocol_hash, format=CONTINUE_FORMAT,
        common_policy_name=common_name,
        intermediate=None, final_text=None, raw_answer_text=None,
        answer_extracted=False, answer_generation_reason=None,
        action_generated_tokens=0, action_charged_tokens=0,
        finish_generated_tokens=0, finish_inserted_tokens=0, finish_charged_tokens=0,
    )
    prefix_ended = any(token in backend.eos_ids for token in prefix)
    if not allocation or prefix_ended:
        answer = _answer(backend, prefix, state.get("question", ""), scorer)
        outcome.update(status="infeasible", done=True, final_answer=answer,
                       answer_extracted=answer is not None, abstained=answer is None,
                       finish_reason="budget_exhausted" if not allocation else "prefix_ended")
        return outcome
    if finish:
        require_common_policy(common_policy)  # Fail before any model generation.
    chunk = _generate(backend, prompt + prefix, allocation, seed, sampling)
    generated = len(chunk.ids)
    if chunk.reason == "length" and generated != allocation:
        raise ValueError("Backend ended a length-limited continuation before its requested cap")
    prefix.extend(chunk.ids)
    spent_after_action = spent + generated
    remaining = total - spent_after_action
    intermediate = _transition(state, backend, prompt, prefix, total, spent_after_action)
    outcome.update(
        intermediate=intermediate, next_state=intermediate if remaining else None,
        done=chunk.reason == "eos" or remaining == 0,
        finish_reason="eos" if chunk.reason == "eos" else
                      "action_step_complete" if remaining else "budget_exhausted",
        action_generated_tokens=generated, action_charged_tokens=generated,
        delta_generated_tokens=generated, delta_charged_tokens=generated,
        total_charged_tokens=spent_after_action, remaining_tokens_after_action=remaining,
        remaining_tokens_after_rollout=remaining, latency_sec=chunk.seconds,
    )
    outcome["traces"].append(_continue_trace(
        backend, prefix, chunk.ids, phase="action", reason=chunk.reason,
        input_tokens=len(prompt) + len(prefix) - generated,
        scorer=scorer, question=state.get("question", "")))
    if outcome["done"]:
        answer = _answer(backend, prefix, state.get("question", ""), scorer)
        outcome.update(final_answer=answer, answer_extracted=answer is not None,
                       abstained=answer is None, next_state=None,
                       final_text=_answer_text(backend, prefix),
                       raw_answer_text=(backend.decode(prefix[prefix.index(backend.think_end_id) + 1:])
                                        if backend.think_end_id in prefix else None))
    if not finish or outcome["done"]:
        return outcome
    return _finish_with_common_policy(outcome, source_backend, common_policy, sampling)


def _answer_text(backend, prefix):
    if backend.think_end_id not in prefix:
        return None
    return getattr(backend, "decode_clean", backend.decode)(
        prefix[prefix.index(backend.think_end_id) + 1:])


def _finish_with_common_policy(outcome, source_backend, common_policy, sampling):
    result = invoke_common_policy(common_policy, outcome["intermediate"], source_backend,
                                   seed=outcome["seed"], sampling=sampling)
    action_generated = outcome["delta_generated_tokens"]
    action_inserted = outcome["delta_inserted_tokens"]
    action_charged = outcome["delta_charged_tokens"]
    outcome.update(
        done=True, next_state=None, finish_reason=result["finish_reason"],
        common_policy_name=policy_name(common_policy),
        final_text=result.get("final_text"), raw_answer_text=result.get("raw_answer_text"),
        answer_generation_reason=result["finish_reason"],
        final_answer=result["final_answer"], answer_extracted=result["final_answer"] is not None,
        abstained=result["final_answer"] is None,
        action_generated_tokens=action_generated, action_inserted_tokens=action_inserted,
        action_charged_tokens=action_charged,
        finish_generated_tokens=result["delta_generated_tokens"],
        finish_inserted_tokens=result["delta_inserted_tokens"],
        finish_charged_tokens=result["delta_charged_tokens"],
        delta_generated_tokens=action_generated + result["delta_generated_tokens"],
        delta_inserted_tokens=action_inserted + result["delta_inserted_tokens"],
        delta_charged_tokens=action_charged + result["delta_charged_tokens"],
        total_charged_tokens=result["total_charged_tokens"],
        remaining_tokens_after_rollout=outcome["total_budget"] - result["total_charged_tokens"],
        latency_sec=outcome["latency_sec"] + result["latency_sec"],
    )
    outcome["traces"].extend(result["traces"])
    if "policy_metadata" in result:
        outcome["common_policy_metadata"] = result["policy_metadata"]
    return outcome


def budget_forcing_action(state: Mapping, backend, *, action_budget: int, seed: int = 43,
                          temperature=None, top_p=None, top_k=None, finish: bool = True,
                          max_waits: int = 1, protocol: Mapping | None = None,
                          sc_repo: Path | None = None, common_policy=None) -> dict:
    """Spend at most one action allocation on reasoning, Wait and/or </think>.

    The rejected closing token is charged but excluded from the retained prefix.
    The caller supplies the common prompt/policy for final-answer delivery.
    """
    _seed(seed)
    if type(finish) is not bool:
        raise ValueError("finish must be boolean")
    source_backend = backend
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
        answer = _answer(backend, prefix, state.get("question", ""), scorer)
        outcome.update(status="infeasible", done=True, final_answer=answer,
                       abstained=answer is None,
                       finish_reason="budget_exhausted" if not allocation else "prefix_ended")
        return outcome
    if finish:
        require_common_policy(common_policy)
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
    if any(token in backend.eos_ids for token in prefix):
        result.update(done=True, next_state=None,
                      finish_reason="answer_found" if result["final_answer"] is not None
                      else "eos_without_answer")
        return result
    if finish and reason != "missing_think_start" and result["total_charged_tokens"] < total:
        return _finish_with_common_policy(result, source_backend, common_policy, sampling)
    return result


def run_action(state: Mapping, backend, *, action: str, action_budget: int | None = None,
               seed: int = 43, temperature=None, top_p=None, top_k=None,
               finish: bool | None = None, max_waits: int | None = None,
               protocol: Mapping | None = None, sc_repo: Path | None = None,
               common_policy=None) -> dict:
    """Dispatch an action plus the injected common policy by default.

    The earlier backend-first/protocol call is accepted for existing callers.
    Explicit flat options override the legacy protocol mapping.
    """
    if not isinstance(state, Mapping) and isinstance(backend, Mapping):
        state, backend = backend, state
    protocol = _options(protocol, temperature=temperature, top_p=top_p, top_k=top_k)
    budget = action_budget if action_budget is not None else protocol.get("action_budget")
    if budget is None:
        raise ValueError("action_budget is required")
    finishing = protocol.get("finish", True) if finish is None else finish
    if type(finishing) is not bool:
        raise ValueError("finish must be boolean")
    if action == "continue":
        return continue_action(state, backend, action_budget=budget,
                               seed=seed, protocol=protocol, sc_repo=sc_repo,
                               finish=finishing, common_policy=common_policy)
    elif action in {"budget_forcing", "bf"}:
        return budget_forcing_action(
            state, backend, action_budget=budget, seed=seed, finish=finishing,
            max_waits=protocol.get("max_waits", 1) if max_waits is None else max_waits,
            protocol=protocol, sc_repo=sc_repo, common_policy=common_policy,
        )
    else:
        raise ValueError(f"Unsupported action: {action}")
