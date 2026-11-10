"""Token-exact Continue and Budget Forcing actions for shared controller states.

The single-step functions match the SC Branch action's state/outcome fields.
``run_action`` optionally applies one common natural finisher after that step.
No action receives a gold answer or mutates the input state.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

from .scoring import load_shared_scorer, resolve_sc_repo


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
              sampling: dict, *, stop_on_think_end: bool = False):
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


def _answer(backend, prefix: list[int], question: str, scorer) -> str | None:
    if backend.think_end_id not in prefix:
        return None
    text = getattr(backend, "decode_clean", backend.decode)(
        prefix[prefix.index(backend.think_end_id) + 1:]
    ).replace("<|im_end|>", "")
    candidate = scorer.extract_math_answer(text)
    return scorer.math_majority_vote([candidate], question=question)


def _base(state: Mapping, action: str, spent: int, allocation: int, scorer) -> dict:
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
            "allocated_action_budget": allocation, "traces": [], "events": [],
            "latency_sec": 0.0, "evaluation_version": scorer.EVALUATION_VERSION}


def _finish_step(outcome: dict, backend, prefix: list[int], total: int,
                 question: str, scorer, *, ended: bool = False) -> dict:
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
    elif ended:
        outcome.update(done=True, finish_reason="eos_without_answer")
    elif outcome["total_charged_tokens"] == total:
        outcome.update(done=True, finish_reason="budget_exhausted")
    else:
        outcome["finish_reason"] = "action_step_complete"
    return outcome


def _trace(backend, prefix: list[int], generated: list[int], *, phase: str,
           reason: str, input_tokens: int, inserted: list[int] | None = None) -> dict:
    inserted = inserted or []
    return {"phase": phase, "generated_ids": list(generated),
            "inserted_ids": list(inserted), "prefix_ids": list(prefix),
            "raw_response": backend.decode(prefix), "finish_reason": reason,
            "delta_generated_tokens": len(generated),
            "delta_inserted_tokens": len(inserted),
            "delta_charged_tokens": len(generated) + len(inserted),
            "input_tokens": input_tokens}


def continue_action(state: Mapping, backend, *, action_budget: int, seed: int,
                    protocol: Mapping | None = None, sc_repo: Path | None = None) -> dict:
    """Continue once from the exact saved prefix; return a single step outcome."""
    _seed(seed)
    protocol = protocol or {}
    prompt, prefix, total, spent = _state(state, backend)
    sampling = _sampling(state, protocol)
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    allocation = _allocation(action_budget, total, spent)
    outcome = _base(state, "continue", spent, allocation, scorer)
    if not allocation or any(token in backend.eos_ids for token in prefix):
        outcome.update(status="infeasible", done=not allocation,
                       finish_reason="budget_exhausted" if not allocation else "prefix_ended")
        return outcome
    chunk = _generate(backend, prompt + prefix, allocation, seed, sampling)
    prefix.extend(chunk.ids)
    outcome["delta_generated_tokens"] = len(chunk.ids)
    outcome["latency_sec"] = chunk.seconds
    outcome["traces"].append(_trace(backend, prefix, chunk.ids, phase="continue_action",
                                    reason=chunk.reason, input_tokens=len(prompt) + len(prefix) - len(chunk.ids)))
    return _finish_step(outcome, backend, prefix, total, state.get("question", ""),
                        scorer, ended=chunk.reason == "eos")


def budget_forcing_action(state: Mapping, backend, *, action_budget: int, seed: int,
                          max_waits: int = 1, protocol: Mapping | None = None,
                          sc_repo: Path | None = None) -> dict:
    """Spend at most one action allocation on reasoning, Wait and/or </think>.

    The rejected closing token is charged but excluded from the retained prefix.
    The common finisher, when requested, generates the answer after this step.
    """
    _seed(seed)
    if type(max_waits) is not int or max_waits < 0:
        raise ValueError("max_waits must be a nonnegative integer")
    protocol = protocol or {}
    prompt, prefix, total, spent = _state(state, backend)
    sampling = _sampling(state, protocol)
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    allocation = _allocation(action_budget, total, spent)
    outcome = _base(state, "budget_forcing", spent, allocation, scorer)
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
                                    inserted=inserted))
    result = _finish_step(outcome, backend, prefix, total, state.get("question", ""),
                          scorer, ended=ended)
    if reason == "missing_think_start":
        result.update(done=True, final_answer=None, finish_reason=reason)
    return result


def run_action(backend, state: Mapping, *, action: str, protocol: Mapping,
               seed: int, sc_repo: Path | None = None) -> dict:
    """Run one action and, by default, a common natural finisher to completion.

    Set protocol["finish"] to False for controller single-step collection. The
    finisher never inserts a token. A still-unfinished thinking trace can
    exhaust the global budget and abstain; BF can force </think> within its step.
    """
    if not isinstance(protocol, Mapping) or "action_budget" not in protocol:
        raise ValueError("protocol needs action_budget")
    if type(protocol.get("finish", True)) is not bool:
        raise ValueError("protocol.finish must be boolean")
    if action == "continue":
        outcome = continue_action(state, backend, action_budget=protocol["action_budget"],
                                  seed=seed, protocol=protocol, sc_repo=sc_repo)
    elif action in {"budget_forcing", "bf"}:
        outcome = budget_forcing_action(
            state, backend, action_budget=protocol["action_budget"], seed=seed,
            max_waits=protocol.get("max_waits", 1), protocol=protocol, sc_repo=sc_repo,
        )
    else:
        raise ValueError(f"Unsupported action: {action}")
    if not protocol.get("finish", True) or outcome["done"] or outcome["status"] != "ok":
        return outcome
    prompt, _, total, _ = _state(state, backend)
    prefix = outcome["traces"][-1]["prefix_ids"]
    remaining = total - outcome["total_charged_tokens"]
    if remaining < 1:
        return outcome
    sampling = _sampling(state, protocol)
    chunk = _generate(backend, prompt + prefix, remaining, (seed + 100000) % 2**32,
                      sampling)
    prefix = prefix + chunk.ids
    outcome["delta_generated_tokens"] += len(chunk.ids)
    outcome["delta_charged_tokens"] += len(chunk.ids)
    outcome["total_charged_tokens"] += len(chunk.ids)
    outcome["remaining_tokens_after_rollout"] = total - outcome["total_charged_tokens"]
    outcome["latency_sec"] += chunk.seconds
    outcome["traces"].append(_trace(backend, prefix, chunk.ids, phase="common_finish",
                                    reason=chunk.reason, input_tokens=len(prompt) + len(prefix) - len(chunk.ids)))
    scorer = load_shared_scorer(resolve_sc_repo(sc_repo))
    outcome["final_answer"] = _answer(backend, prefix, state.get("question", ""), scorer)
    outcome["done"] = True
    outcome["finish_reason"] = ("answer_found" if outcome["final_answer"] is not None else
                                "eos_without_answer" if chunk.reason == "eos" else
                                "budget_exhausted")
    assert outcome["delta_charged_tokens"] == (outcome["delta_generated_tokens"] +
                                                outcome["delta_inserted_tokens"])
    assert outcome["total_charged_tokens"] <= total
    return outcome
