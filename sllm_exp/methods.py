"""Single, budget-forcing, and same-state Continue rollouts."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from typing import Mapping, Protocol

from .backend import Chunk


class Backend(Protocol):
    think_start_id: int
    think_end_id: int
    eos_ids: set[int]
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def generate(self, prefix: list[int], limit: int, seed: int, stop_on_think_end: bool = False) -> Chunk: ...


@dataclass
class Result:
    output_ids: list[int]
    final_text: str | None
    charged_tokens: int
    generated_tokens: int
    inserted_tokens: int
    seconds: float
    finish_reason: str
    events: list[dict]
    input_tokens_processed: int = 0

    def as_json(self) -> dict:
        return asdict(self)


def final_text(backend: Backend, output_ids: list[int]) -> str | None:
    if backend.think_end_id not in output_ids:
        return None
    # The first accepted closing delimiter ends the reasoning channel.
    pos = output_ids.index(backend.think_end_id)
    decode = getattr(backend, "decode_clean", backend.decode)
    text = decode(output_ids[pos + 1 :]).strip()
    return text or None


def single(backend: Backend, prompt: list[int], budget: int, seed: int) -> Result:
    chunk = backend.generate(prompt, budget, seed)
    return Result(chunk.ids, final_text(backend, chunk.ids), len(chunk.ids),
                  len(chunk.ids), 0, chunk.seconds, chunk.reason,
                  [{"phase": "single", "tokens": len(chunk.ids), "reason": chunk.reason,
                    "generated_ids": chunk.ids, "input_tokens": len(prompt)}],
                  input_tokens_processed=len(prompt))


def budget_forcing(
    backend: Backend, prompt: list[int], budget: int, think_limit: int,
    seed: int, max_waits: int = 3, wait_text: str = "Wait",
) -> Result:
    if budget < 3 or not 1 < think_limit < budget or type(max_waits) is not int or max_waits < 0:
        raise ValueError("Need 1 < think_limit < total budget and max_waits >= 0")
    if not isinstance(wait_text, str) or not wait_text or not wait_text.strip():
        raise ValueError("wait_text must be a nonempty string")
    prefix = list(prompt)
    output: list[int] = []
    events: list[dict] = []
    charged = generated = inserted = 0
    seconds = 0.0
    input_tokens = 0
    waits = 0
    wait_ids = backend.encode(wait_text)
    if not wait_ids:
        raise ValueError("Wait tokenization is empty")
    finish = "length"
    while charged < think_limit:
        # Reserve one token for a forced </think> if the model never emits it.
        limit = think_limit - charged - 1
        if limit < 1:
            break
        input_tokens += len(prefix)
        chunk = backend.generate(prefix, limit, seed + waits, stop_on_think_end=True)
        generated += len(chunk.ids)
        charged += len(chunk.ids)
        seconds += chunk.seconds
        events.append({"phase": "thinking", "tokens": len(chunk.ids), "reason": chunk.reason,
                       "generated_ids": chunk.ids, "input_tokens": len(prefix)})
        # A malformed/non-thinking response must not be rewritten as though
        # it were a valid Qwen3 thinking trace.
        start_id = getattr(backend, "think_start_id", None)
        if start_id is not None and start_id not in prefix and start_id not in chunk.ids:
            output.extend(chunk.ids)
            events.append({"phase": "protocol", "reason": "missing_think_start"})
            return Result(output, None, charged, generated, inserted, seconds,
                          "missing_think_start", events, input_tokens)
        if chunk.reason == "think_end":
            if waits < max_waits and charged + len(wait_ids) + 1 < think_limit:
                # The rejected closing token was generated, so it still costs one token.
                prefix.extend(chunk.ids[:-1])
                output.extend(chunk.ids[:-1])
                prefix.extend(wait_ids)
                output.extend(wait_ids)
                charged += len(wait_ids)
                inserted += len(wait_ids)
                waits += 1
                events.append({"phase": "wait", "tokens": len(wait_ids),
                               "reason": "early_think_end", "source": "budget_forcing",
                               "inserted_text": wait_text, "inserted_ids": list(wait_ids)})
                continue
            prefix.extend(chunk.ids)
            output.extend(chunk.ids)
            finish = "natural_think_end"
            break
        prefix.extend(chunk.ids)
        output.extend(chunk.ids)
        if chunk.reason == "eos":
            return Result(output, None, charged, generated, inserted, seconds,
                          "eos_before_answer", events, input_tokens)
        break
    if backend.think_end_id not in output:
        if charged >= budget:
            return Result(output, None, charged, generated, inserted, seconds,
                          "budget_exhausted", events, input_tokens)
        prefix.append(backend.think_end_id)
        output.append(backend.think_end_id)
        charged += 1
        inserted += 1
        events.append({"phase": "force_end", "tokens": 1,
                       "reason": "think_limit", "inserted_ids": [backend.think_end_id]})
        finish = "forced_think_end"
    input_tokens += len(prefix)
    answer = backend.generate(prefix, budget - charged, seed + 1000 + waits)
    prefix.extend(answer.ids)
    output.extend(answer.ids)
    generated += len(answer.ids)
    charged += len(answer.ids)
    seconds += answer.seconds
    events.append({"phase": "answer", "tokens": len(answer.ids), "reason": answer.reason,
                   "generated_ids": answer.ids, "input_tokens": len(prefix) - len(answer.ids)})
    assert charged <= budget
    assert charged == generated + inserted
    return Result(output, final_text(backend, output), charged, generated,
                  inserted, seconds, finish + "/" + answer.reason, events,
                  input_tokens)


def _state_hash(prompt_ids: list[int], prefix_ids: list[int], reason: str) -> str:
    payload = {"prompt_ids": prompt_ids, "prefix_ids": prefix_ids,
               "prefix_reason": reason}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def collect_reasoning_state(
    backend: Backend, prompt: list[int], prefix_tokens: int, seed: int,
) -> dict:
    """Generate one JSON-serializable state for every action on this problem.

    The state has no gold answer. An early </think> or EOS is recorded but is
    not an unfinished state on which counterfactual actions can be compared.
    """
    if prefix_tokens < 1:
        raise ValueError("prefix_tokens must be positive")
    shared = backend.generate(list(prompt), prefix_tokens, seed,
                              stop_on_think_end=True)
    prompt_ids = list(prompt)
    prefix_ids = list(shared.ids)
    return {
        "schema_version": 1,
        "prompt_ids": prompt_ids,
        "prefix_ids": prefix_ids,
        "full_context_ids": prompt_ids + prefix_ids,
        "prefix_tokens": len(prefix_ids),
        "prefix_limit": prefix_tokens,
        "prefix_seconds": shared.seconds,
        "prefix_reason": shared.reason,
        "prefix_seed": seed,
        "prefix_input_tokens_processed": len(prompt_ids),
        "eligible_for_counterfactual": shared.reason == "length",
        "state_sha256": _state_hash(prompt_ids, prefix_ids, shared.reason),
    }


def _validate_reasoning_state(state: Mapping) -> tuple[list[int], list[int]]:
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported reasoning-state schema")
    prompt_ids = state["prompt_ids"]
    prefix_ids = state["prefix_ids"]
    if not isinstance(prompt_ids, list) or not isinstance(prefix_ids, list):
        raise ValueError("State token IDs must be lists")
    if (state["full_context_ids"] != prompt_ids + prefix_ids or
            state["prefix_tokens"] != len(prefix_ids) or
            state["prefix_input_tokens_processed"] != len(prompt_ids) or
            state["eligible_for_counterfactual"] != (state["prefix_reason"] == "length") or
            state["state_sha256"] != _state_hash(prompt_ids, prefix_ids,
                                                  state["prefix_reason"])):
        raise ValueError("Reasoning state is inconsistent or was changed")
    return prompt_ids, prefix_ids


def continue_from_state(
    backend: Backend, state: Mapping, budget: int, action_tokens: int,
    seed: int, k: int = 2,
) -> list[Result]:
    """Run K Continue outcomes from the exact same unfinished token prefix.

    `budget` caps each counterfactual outcome, not all offline label-collection
    rollouts together. The shared prefix is physically generated only once.
    """
    prompt_ids, prefix_ids = _validate_reasoning_state(state)
    if not 0 < action_tokens < budget - len(prefix_ids) or k < 1:
        raise ValueError("Invalid action/budget/K for reasoning state")
    if not state["eligible_for_counterfactual"]:
        return []
    results = []
    state_prefix = prompt_ids + prefix_ids
    for rollout in range(k):
        action = backend.generate(list(state_prefix), action_tokens,
                                  seed + 10000 + rollout)
        remaining = budget - len(prefix_ids) - len(action.ids)
        finish_ids: list[int] = []
        finish_reason = "not_needed"
        finish_seconds = 0.0
        finish_input_tokens = 0
        if action.reason != "eos" and remaining > 0:
            finish_input_tokens = len(state_prefix) + len(action.ids)
            finish_chunk = backend.generate(state_prefix + action.ids, remaining,
                                            seed + 20000 + rollout)
            finish_ids = finish_chunk.ids
            finish_reason = finish_chunk.reason
            finish_seconds = finish_chunk.seconds
        output = prefix_ids + action.ids + finish_ids
        charged = len(output)
        assert charged <= budget
        results.append(Result(
            output, final_text(backend, output), charged, charged, 0,
            state["prefix_seconds"] + action.seconds + finish_seconds,
            "continue/" + finish_reason,
            [{"phase": "shared_prefix", "tokens": len(prefix_ids),
              "reason": state["prefix_reason"], "generated_ids": prefix_ids,
              "input_tokens": len(prompt_ids)},
             {"phase": "continue_action", "tokens": len(action.ids),
              "reason": action.reason, "generated_ids": action.ids,
              "input_tokens": len(state_prefix)},
             {"phase": "common_finish", "tokens": len(finish_ids),
              "reason": finish_reason, "generated_ids": finish_ids,
              "input_tokens": finish_input_tokens}],
            len(prompt_ids) + len(state_prefix) + finish_input_tokens,
        ))
    # A counterfactual dataset incurs all K rollouts to collect labels. A
    # deployed policy pays only for actions it actually executes.
    return results


def complete_early_state(
    backend: Backend, state: Mapping, budget: int, seed: int,
) -> Result:
    """Score a prefix that ended before branching, outside the K-way labels."""
    prompt_ids, prefix_ids = _validate_reasoning_state(state)
    if state["eligible_for_counterfactual"]:
        raise ValueError("An unfinished state must use continue_from_state")
    if len(prefix_ids) > budget:
        raise ValueError("Shared prefix exceeds the per-problem budget")
    output = list(prefix_ids)
    events = [{"phase": "shared_prefix", "tokens": len(prefix_ids),
               "reason": state["prefix_reason"], "generated_ids": prefix_ids,
               "input_tokens": len(prompt_ids)}]
    generated = len(prefix_ids)
    seconds = state["prefix_seconds"]
    input_tokens = len(prompt_ids)
    reason = "early_" + state["prefix_reason"]
    if state["prefix_reason"] == "think_end" and generated < budget:
        context = prompt_ids + prefix_ids
        remaining = budget - generated
        answer = backend.generate(context, remaining, seed + 30000)
        output.extend(answer.ids)
        generated += len(answer.ids)
        seconds += answer.seconds
        input_tokens += len(context)
        reason += "/" + answer.reason
        events.append({"phase": "early_answer", "tokens": len(answer.ids),
                       "reason": answer.reason, "generated_ids": answer.ids,
                       "input_tokens": len(context)})
    return Result(output, final_text(backend, output), generated, generated,
                  0, seconds, reason, events, input_tokens)


def continue_rollouts(
    backend: Backend, prompt: list[int], budget: int, prefix_tokens: int,
    action_tokens: int, seed: int, k: int = 2,
) -> tuple[dict, list[Result]]:
    """Backward-compatible wrapper; new action code can reuse the state above."""
    if not 0 < prefix_tokens < budget:
        raise ValueError("Invalid prefix/budget")
    state = collect_reasoning_state(backend, prompt, prefix_tokens, seed)
    return state, continue_from_state(backend, state, budget, action_tokens,
                                      seed, k)
