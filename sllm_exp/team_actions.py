"""Continue and BF under the shared AR action/finish/budget contract.

This is a separate entry point from the archived BF pilot. It accepts the
team's saved states without changing them. The action phase is the only place
where BF differs from Continue: BF can reject an early </think> and insert
`` Wait``. Both actions use the same answer finisher and token accounting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from collections.abc import Mapping

from .controller_actions import _generate, _seed, _state


ACTION_FORMAT = "chen-outcome-v1"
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
    """The common fields and hash match AR's ActionProtocol at a2abdbb."""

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


def _derive_seed(base_seed: int, *parts) -> int:
    payload = json.dumps([base_seed, *parts], separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big") % (2**31 - 1)


def _state_id(prompt_ids: list[int], prefix_ids: list[int], budget: int, spent: int) -> str:
    payload = json.dumps([prompt_ids, prefix_ids, budget, spent], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _outcome_id(state_id: str, action: str, seed: int, finish: str, phash: str) -> str:
    payload = json.dumps([state_id, action, seed, finish, phash], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def run_action(backend, state: Mapping, action: str, protocol: ActionProtocol,
               seed: int, finish: str = "answer_now") -> dict:
    """Run one terminal outcome using AR's call shape and shared finish rules.

    ``final_answer`` remains null as in AR's raw outcomes. Grade ``final_text``
    separately with the team's v5 scorer. BF rejects/charges a sampled close
    token and inserts/charges Wait; its trace records both retained and rejected
    IDs so the spent total can be audited.
    """
    if not isinstance(protocol, ActionProtocol):
        raise TypeError("protocol must be ActionProtocol")
    if action not in ("continue", "budget_forcing"):
        raise ValueError("action must be continue or budget_forcing")
    if finish not in FINISHES:
        raise ValueError(f"finish must be one of {FINISHES}")
    _seed(seed)
    prompt, prefix, budget, spent = _state(state, backend)
    if any(key in state for key in ("gold", "gold_answer", "answer", "correct")):
        raise ValueError("action state must not carry a gold answer")
    phash = protocol.hash()
    base = {"outcome_id": _outcome_id(state["state_id"], action, seed, finish, phash),
            "state_id": state["state_id"], "problem_id": state["problem_id"],
            "action": action, "seed": seed, "finish": finish,
            "protocol_hash": phash, "format": ACTION_FORMAT}
    room = budget - spent
    allocation = min(protocol.delta, room - protocol.finish_reserve)
    if backend.think_end_id in prefix or any(t in backend.eos_ids for t in prefix):
        reason = "prefix_already_ended"
    elif allocation < 1:
        reason = "insufficient_budget"
    else:
        reason = None
    if reason is not None:
        return {**base, "status": "infeasible", "done": room <= 0,
                "final_answer": None, "final_text": None,
                "finish_reason": reason, "delta_generated_tokens": 0,
                "delta_inserted_tokens": 0, "delta_charged_tokens": 0,
                "total_charged_tokens": spent, "intermediate": None, "traces": []}

    sampling = {"temperature": protocol.temperature, "top_p": protocol.top_p,
                "top_k": protocol.top_k}
    original_prefix = list(prefix)
    action_generated: list[int] = []
    action_inserted: list[int] = []
    rejected: list[int] = []
    action_reason = None
    wait_ids = backend.encode(" Wait") if action == "budget_forcing" else []
    if action == "budget_forcing" and not wait_ids:
        raise ValueError("Wait tokenization is empty")
    waits = 0
    while allocation - len(action_generated) - len(action_inserted) > 0:
        limit = allocation - len(action_generated) - len(action_inserted)
        action_seed_parts = ("action", action) if action == "continue" else ("action", action, waits)
        chunk = _generate(backend, prompt + prefix, limit,
                          _derive_seed(seed, *action_seed_parts), sampling,
                          stop_on_think_end=True)
        action_generated.extend(chunk.ids)
        action_reason = chunk.reason
        remaining = allocation - len(action_generated) - len(action_inserted)
        if (action == "budget_forcing" and chunk.reason == "think_end" and
                waits == 0 and remaining > len(wait_ids)):
            prefix.extend(chunk.ids[:-1])
            rejected.append(chunk.ids[-1])
            prefix.extend(wait_ids)
            action_inserted.extend(wait_ids)
            waits += 1
            continue
        prefix.extend(chunk.ids)
        break

    traces = [{"phase": "action", "token_ids": action_generated,
               "reason": action_reason, "input_len": len(prompt) + len(original_prefix),
               "charged": True}]
    if action_inserted:
        traces.append({"phase": "budget_forcing_wait", "token_ids": action_inserted,
                       "rejected_ids": rejected, "charged": True})
    action_spent = spent + len(action_generated) + len(action_inserted)
    intermediate = {"state_id": _state_id(prompt, prefix, budget, action_spent),
                    "parent_state_id": state["state_id"],
                    "problem_id": state["problem_id"],
                    "prompt_len": len(prompt), "prefix_len": len(prefix),
                    "total_budget": budget, "spent_tokens": action_spent,
                    "thinking_closed": bool(prefix and prefix[-1] == backend.think_end_id),
                    "ended": bool(prefix and prefix[-1] in backend.eos_ids)}

    extended: list[int] = []
    if (finish == "think_to_budget" and prefix[-1] != backend.think_end_id and
            prefix[-1] not in backend.eos_ids):
        limit = budget - action_spent - protocol.finish_reserve
        if limit > 0:
            chunk = _generate(backend, prompt + prefix, limit,
                              _derive_seed(seed, "extend", action), sampling,
                              stop_on_think_end=True)
            extended = list(chunk.ids)
            traces.append({"phase": "think_to_budget", "token_ids": extended,
                           "reason": chunk.reason, "input_len": len(prompt) + len(prefix),
                           "charged": True})
            prefix.extend(extended)

    forced: list[int] = []
    answer_ids: list[int] = []
    answer_reason = None
    if prefix[-1] not in backend.eos_ids:
        if backend.think_end_id not in prefix:
            forced = backend.encode(protocol.force_text)
            if not forced or backend.think_end_id not in forced:
                raise ValueError("force_text did not tokenize to a thinking close")
            if spent + len(action_generated) + len(action_inserted) + len(extended) + len(forced) > budget:
                forced = []
            else:
                prefix.extend(forced)
                traces.append({"phase": "forced_insert", "token_ids": forced,
                               "charged": True})
        available = budget - spent - len(action_generated) - len(action_inserted) - len(extended) - len(forced)
        limit = min(protocol.answer_max_tokens, available)
        if limit > 0 and backend.think_end_id in prefix:
            chunk = _generate(backend, prompt + prefix, limit,
                              _derive_seed(seed, "answer", action), sampling)
            answer_ids = list(chunk.ids)
            answer_reason = chunk.reason
            traces.append({"phase": "answer", "token_ids": answer_ids,
                           "reason": answer_reason, "charged": True})

    generated = len(action_generated) + len(extended) + len(answer_ids)
    inserted = len(action_inserted) + len(forced)
    charged = generated + inserted
    total = spent + charged
    if total > budget:
        raise AssertionError("action exceeded total token budget")
    if prefix[-1] in backend.eos_ids and not answer_ids:
        finish_reason = "ended_in_thinking"
    elif not answer_ids:
        finish_reason = "budget_exhausted"
    elif forced:
        finish_reason = "forced_answer"
    else:
        finish_reason = "natural_answer"
    if answer_ids and answer_reason == "length":
        finish_reason += "_truncated"
    decode = getattr(backend, "decode_clean", backend.decode)
    final_text = decode(answer_ids) if answer_ids else (
        decode((action_generated + extended)[-1024:])
        if prefix[-1] in backend.eos_ids else None)
    return {**base, "status": "ok", "done": True, "final_answer": None,
            "final_text": final_text, "finish_reason": finish_reason,
            "delta_generated_tokens": generated, "delta_inserted_tokens": inserted,
            "delta_charged_tokens": charged, "total_charged_tokens": total,
            "intermediate": intermediate, "traces": traces}
