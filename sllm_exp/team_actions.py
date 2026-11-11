"""Terminal and resumable Continue on the team's token-exact controller state.

Budget Forcing is an independent baseline. ``run_action`` uses AR's common
terminal finish, while ``run_continue_step`` returns a full reusable state.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import hashlib
import json

from .controller_actions import _generate, _sampling, _seed, _state


ACTION_FORMAT = "chen-outcome-v1"
STEP_FORMAT = "continue-transition-v1"
METHOD_VERSION = "natural-continue-v2"
NATURAL_FORMAT = "natural-continue-v1"
FINISHES = ("answer_now", "think_to_budget")
RESTART_NOTE_HEAD = (
    "\n\nBelow is an earlier attempt at this problem. It was stopped before it finished, "
    "and it may contain mistakes. Do not repeat it or continue it. Start over and solve "
    "the problem again from the beginning, checking each step and taking a different "
    "approach wherever the earlier attempt may have gone wrong.\n\n<earlier_attempt>\n"
)
RESTART_NOTE_TAIL = "\n</earlier_attempt>"


@dataclass(frozen=True)
class ActionProtocol:
    """Common fields, defaults, and hash match AR's ActionProtocol at a2abdbb."""

    delta: int = 512
    finish_reserve: int = 512
    answer_max_tokens: int = 1024
    force_text: str = "</think>\n\n"
    restart_mode: str = "informed"
    restart_note_head: str = RESTART_NOTE_HEAD
    restart_note_tail: str = RESTART_NOTE_TAIL
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in
               (self.delta, self.finish_reserve, self.answer_max_tokens)):
            raise ValueError("delta, finish_reserve and answer_max_tokens must be positive")
        if self.restart_mode not in ("informed", "fresh"):
            raise ValueError("restart_mode must be 'informed' or 'fresh'")
        if "</think>" not in self.force_text:
            raise ValueError("force_text must close the thinking block")

    def to_dict(self) -> dict:
        return {**asdict(self), "format": ACTION_FORMAT}

    def hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _derive_seed(base_seed: int, phase: str) -> int:
    """Match AR's per-phase seed for Continue."""
    payload = json.dumps([base_seed, phase, "continue"],
                         separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def _state_id(prompt_ids: list[int], prefix_ids: list[int], budget: int, spent: int) -> str:
    payload = json.dumps([prompt_ids, prefix_ids, budget, spent], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _outcome_id(state_id: str, seed: int, protocol_hash: str,
                finish: str | None = None) -> str:
    parts = [state_id, "continue", seed]
    if finish is not None:
        parts.append(finish)
    parts.append(protocol_hash)
    payload = json.dumps(parts,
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


def _continue_step(backend, state: Mapping, action: str, protocol: ActionProtocol,
                   seed: int, *, stop_on_think_end: bool) -> dict:
    """Continue P+H once, returning either a final output or a reusable state.

    No token is inserted. In step mode the call can cross ``</think>`` and
    naturally finish an answer. A cutoff returns all exact IDs and cost.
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
            "action": "continue", "seed": seed, "format": STEP_FORMAT,
            "method_version": METHOD_VERSION,
            "protocol_hash": phash, "total_budget": budget,
            "spent_tokens_before_action": spent,
            "remaining_tokens_before_action": remaining,
            "allocated_action_budget": max(0, allocation)}

    if any(token in backend.eos_ids for token in prefix) or (
            stop_on_think_end and backend.think_end_id in prefix):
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
    chunk = _generate(backend, prompt + prefix, allocation,
                      _derive_seed(seed, "action"), sampling,
                      stop_on_think_end=stop_on_think_end)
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


def run_continue_step(backend, state: Mapping, action: str,
                      protocol: ActionProtocol, seed: int) -> dict:
    """Return a reusable ``next_state`` when Continue reaches its action cap."""
    return _continue_step(backend, state, action, protocol, seed,
                          stop_on_think_end=False)


def run_natural_continue(backend, state: Mapping, action: str,
                         protocol: ActionProtocol, seed: int) -> dict:
    """Without a controller, generate naturally until EOS or the global cap.

    This mode does not use ``delta`` or ``finish_reserve`` and never inserts a
    control token. An unfinished trace at the global cap is an abstention.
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
    base = {"outcome_id": _outcome_id(state["state_id"], seed, protocol.hash(),
                                       "natural"),
            "state_id": state["state_id"], "problem_id": state["problem_id"],
            "action": "continue", "seed": seed, "format": NATURAL_FORMAT,
            "method_version": "natural-uncontrolled-v1",
            "protocol_hash": protocol.hash(), "total_budget": budget,
            "spent_tokens_before_action": spent,
            "remaining_tokens_before_action": remaining,
            "allocated_action_budget": remaining}
    if remaining <= 0 or any(token in backend.eos_ids for token in prefix):
        return {**base, "status": "infeasible", "done": True,
                "final_answer": None, "final_text": None,
                "finish_reason": ("budget_exhausted" if remaining <= 0
                                  else "prefix_already_ended"),
                "delta_generated_tokens": 0, "delta_inserted_tokens": 0,
                "delta_charged_tokens": 0, "total_charged_tokens": spent,
                "remaining_tokens_after_action": remaining,
                "intermediate": None, "next_state": None, "traces": []}
    chunk = _generate(backend, prompt + prefix, remaining,
                      _derive_seed(seed, "action"),
                      _sampling(state, protocol.to_dict()),
                      stop_on_think_end=False)
    prefix.extend(chunk.ids)
    new_spent = spent + len(chunk.ids)
    if chunk.reason == "length" and new_spent != budget:
        raise ValueError("Backend ended a length-limited generation before its requested cap")
    ended = chunk.reason == "eos"
    decode = getattr(backend, "decode_clean", backend.decode)
    answer_ids = (prefix[prefix.index(backend.think_end_id) + 1:]
                  if backend.think_end_id in prefix else prefix)
    return {**base, "status": "ok", "done": True, "final_answer": None,
            "final_text": decode(answer_ids) if ended else None,
            "finish_reason": "natural_eos" if ended else "budget_exhausted",
            "delta_generated_tokens": len(chunk.ids), "delta_inserted_tokens": 0,
            "delta_charged_tokens": len(chunk.ids),
            "total_charged_tokens": new_spent,
            "remaining_tokens_after_action": budget - new_spent,
            "intermediate": None, "next_state": None,
            "traces": [{"phase": "continue", "token_ids": list(chunk.ids),
                        "reason": chunk.reason, "input_len": len(prompt) + len(prefix) - len(chunk.ids),
                        "charged": True}]}


def run_action(backend, state: Mapping, action: str, protocol: ActionProtocol,
               seed: int, finish: str = "answer_now") -> dict:
    """Return a terminal outcome after natural Continue and the shared finish."""
    if finish not in FINISHES:
        raise ValueError(f"finish must be one of {FINISHES}")
    step = _continue_step(backend, state, action, protocol, seed,
                          stop_on_think_end=False)
    prompt, prefix, budget, spent = _state(state, backend)
    phash = protocol.hash()
    base = {"outcome_id": _outcome_id(state["state_id"], seed, phash, finish),
            "state_id": state["state_id"], "problem_id": state["problem_id"],
            "action": "continue", "seed": seed, "finish": finish,
            "method_version": METHOD_VERSION,
            "protocol_hash": phash, "format": ACTION_FORMAT}
    if step["status"] != "ok":
        reason = ("insufficient_budget" if step["finish_reason"] == "insufficient_action_room"
                  else step["finish_reason"])
        return {**base, "status": "infeasible", "done": budget - spent <= 0,
                "final_answer": None, "final_text": None, "finish_reason": reason,
                "delta_generated_tokens": 0, "delta_inserted_tokens": 0,
                "delta_charged_tokens": 0, "total_charged_tokens": spent,
                "intermediate": None, "traces": []}

    action_ids = list(step["traces"][0]["token_ids"])
    action_reason = step["traces"][0]["reason"]
    current = prefix + action_ids
    traces = [{"phase": "action", "token_ids": action_ids,
               "reason": action_reason, "input_len": len(prompt) + len(prefix),
               "charged": True}]
    sampling = _sampling(state, protocol.to_dict())
    extended: list[int] = []
    if (finish == "think_to_budget" and backend.think_end_id not in current and
            current[-1] not in backend.eos_ids):
        limit = budget - spent - len(action_ids) - protocol.finish_reserve
        if limit > 0:
            chunk = _generate(backend, prompt + current, limit,
                              _derive_seed(seed, "extend"), sampling,
                              stop_on_think_end=True)
            extended = list(chunk.ids)
            traces.append({"phase": "think_to_budget", "token_ids": extended,
                           "reason": chunk.reason, "input_len": len(prompt) + len(current),
                           "charged": True})
            current.extend(extended)

    forced: list[int] = []
    answer_ids: list[int] = []
    answer_reason = None
    # Natural Continue may already have written part or all of the answer.
    # Keep that portion when reporting the terminal text.
    prior_answer_ids = (current[current.index(backend.think_end_id) + 1:]
                        if backend.think_end_id in current else [])
    if current[-1] not in backend.eos_ids:
        if backend.think_end_id not in current:
            forced = backend.encode(protocol.force_text)
            if not forced or backend.think_end_id not in forced:
                raise ValueError("force_text did not tokenize to a thinking close")
            if spent + len(action_ids) + len(extended) + len(forced) > budget:
                raise ValueError("force_text exceeds remaining token budget")
            current.extend(forced)
            traces.append({"phase": "forced_insert", "token_ids": forced,
                           "charged": True})
        available = budget - spent - len(action_ids) - len(extended) - len(forced)
        limit = min(protocol.answer_max_tokens, available)
        if limit > 0:
            chunk = _generate(backend, prompt + current, limit,
                              _derive_seed(seed, "answer"), sampling)
            answer_ids = list(chunk.ids)
            answer_reason = chunk.reason
            traces.append({"phase": "answer", "token_ids": answer_ids,
                           "reason": answer_reason, "charged": True})

    generated = len(action_ids) + len(extended) + len(answer_ids)
    inserted = len(forced)
    charged = generated + inserted
    total = spent + charged
    if total > budget:
        raise AssertionError("Continue exceeded total token budget")
    if current[-1] in backend.eos_ids and not answer_ids:
        finish_reason = ("natural_answer" if backend.think_end_id in current
                         else "ended_in_thinking")
    elif not answer_ids:
        finish_reason = "budget_exhausted"
    elif forced:
        finish_reason = "forced_answer"
    else:
        finish_reason = "natural_answer"
    if answer_ids and answer_reason == "length":
        finish_reason += "_truncated"
    decode = getattr(backend, "decode_clean", backend.decode)
    final_text = (decode(prior_answer_ids + answer_ids) if prior_answer_ids or answer_ids else
                  decode(action_ids[-1024:]) if current[-1] in backend.eos_ids else None)
    return {**base, "status": "ok", "done": True, "final_answer": None,
            "final_text": final_text, "finish_reason": finish_reason,
            "delta_generated_tokens": generated, "delta_inserted_tokens": inserted,
            "delta_charged_tokens": charged, "total_charged_tokens": total,
            "intermediate": step["intermediate"], "traces": traces}
