"""A resumable Continue transition for the team's token-exact controller state.

Budget Forcing is a separate baseline. This module does no Wait insertion,
forced closing, grading, or automatic answer finish. It returns a full
``next_state`` whenever another action can still spend tokens.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json

from .controller_actions import _generate, _sampling, _seed, _state


FORMAT = "continue-transition-v1"


@dataclass(frozen=True)
class ActionProtocol:
    """Action allowance and sampling; values match AR's common defaults."""

    delta: int = 512
    finish_reserve: int = 512
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    def __post_init__(self):
        if (type(self.delta) is not int or self.delta < 1 or
                type(self.finish_reserve) is not int or self.finish_reserve < 1):
            raise ValueError("delta and finish_reserve must be positive integers")

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _derive_seed(base_seed: int) -> int:
    """Match AR's action-stage seed for Continue."""
    payload = json.dumps([base_seed, "action", "continue"],
                         separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def _state_id(prompt_ids: list[int], prefix_ids: list[int], budget: int, spent: int) -> str:
    payload = json.dumps([prompt_ids, prefix_ids, budget, spent], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _outcome_id(state_id: str, seed: int, protocol_hash: str) -> str:
    payload = json.dumps([state_id, "continue", seed, protocol_hash],
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def _next_state(state: Mapping, prompt: list[int], prefix: list[int],
                budget: int, spent: int, think_end_id: int) -> dict:
    """Keep the shared six-field schema and update optional identity fields."""
    next_state = {key: state[key] for key in (
        "problem_id", "question", "model_name", "model_revision", "quantization",
        "tokenizer_fingerprint", "generation_signature", "enable_thinking",
        "temperature", "top_p", "top_k",
    ) if key in state}
    next_state.update(state_id=_state_id(prompt, prefix, budget, spent),
                      prompt_ids=list(prompt), prefix_ids=list(prefix),
                      total_budget=budget, spent_tokens=spent,
                      remaining_tokens=budget - spent,
                      has_thinking_end=think_end_id in prefix)
    return next_state


def run_action(backend, state: Mapping, action: str, protocol: ActionProtocol,
               seed: int) -> dict:
    """Continue P+H once, returning either a final output or a reusable state.

    No token is inserted. The single generation call can cross ``</think>``
    and naturally finish an answer. An action-length cutoff returns all exact
    token IDs and updated historical cost in ``next_state`` for the controller.
    """
    if action != "continue":
        raise ValueError("This module implements only the continue action")
    if not isinstance(protocol, ActionProtocol):
        raise TypeError("protocol must be ActionProtocol")
    _seed(seed)
    if any(key in state for key in ("gold", "gold_answer", "answer", "correct")):
        raise ValueError("action state must not carry a gold answer")
    prompt, prefix, budget, spent = _state(state, backend)
    remaining = budget - spent
    allocation = min(protocol.delta, remaining - protocol.finish_reserve)
    phash = protocol.hash()
    base = {"outcome_id": _outcome_id(state["state_id"], seed, phash),
            "state_id": state["state_id"], "problem_id": state["problem_id"],
            "action": "continue", "seed": seed, "format": FORMAT,
            "protocol_hash": phash, "total_budget": budget,
            "spent_tokens_before_action": spent,
            "remaining_tokens_before_action": remaining,
            "allocated_action_budget": max(0, allocation)}

    if any(token in backend.eos_ids for token in prefix):
        reason = "prefix_already_ended"
    elif remaining <= 0:
        reason = "budget_exhausted"
    elif allocation < 1:
        reason = "insufficient_action_room"
    else:
        reason = None
    if reason is not None:
        resumable = reason == "insufficient_action_room"
        unchanged_state = _next_state(state, prompt, prefix, budget, spent,
                                      backend.think_end_id) if resumable else None
        if unchanged_state is not None:
            unchanged_state["state_id"] = state["state_id"]
        return {**base, "status": "infeasible", "done": not resumable,
                "final_answer": None, "final_text": None,
                "finish_reason": reason, "delta_generated_tokens": 0,
                "delta_inserted_tokens": 0, "delta_charged_tokens": 0,
                "total_charged_tokens": spent, "remaining_tokens_after_action": remaining,
                "intermediate": None, "next_state": unchanged_state,
                "traces": []}

    sampling = _sampling(state, asdict(protocol))
    chunk = _generate(backend, prompt + prefix, allocation, _derive_seed(seed),
                      sampling, stop_on_think_end=False)
    prefix.extend(chunk.ids)
    new_spent = spent + len(chunk.ids)
    if new_spent > budget:
        raise AssertionError("Continue exceeded total token budget")
    complete = chunk.reason == "eos"
    # A missing EOS is a cutoff, including when the model has emitted </think>
    # and only part of its answer. The exact partial output stays in next_state.
    transition_state = _next_state(state, prompt, prefix, budget, new_spent,
                                   backend.think_end_id)
    intermediate = {"state_id": transition_state["state_id"],
                    "parent_state_id": state["state_id"],
                    "problem_id": state["problem_id"],
                    "prompt_len": len(prompt), "prefix_len": len(prefix),
                    "total_budget": budget, "spent_tokens": new_spent,
                    "thinking_closed": backend.think_end_id in prefix,
                    "ended": complete}
    if complete:
        answer_ids = (prefix[prefix.index(backend.think_end_id) + 1:]
                      if backend.think_end_id in prefix else prefix)
        decode = getattr(backend, "decode_clean", backend.decode)
        final_text = decode(answer_ids)
        next_state = None
        finish_reason = "natural_eos"
    else:
        final_text = None
        next_state = transition_state
        finish_reason = "action_limit" if new_spent < budget else "budget_exhausted"
    return {**base, "status": "ok", "done": complete or new_spent == budget,
            "final_answer": None, "final_text": final_text,
            "finish_reason": finish_reason,
            "delta_generated_tokens": len(chunk.ids), "delta_inserted_tokens": 0,
            "delta_charged_tokens": len(chunk.ids),
            "total_charged_tokens": new_spent,
            "remaining_tokens_after_action": budget - new_spent,
            "intermediate": intermediate,
            "next_state": next_state if new_spent < budget else None,
            "traces": [{"phase": "continue", "token_ids": list(chunk.ids),
                        "reason": chunk.reason, "input_len": len(prompt) + len(prefix) - len(chunk.ids),
                        "charged": True}]}
