"""Single, budget-forcing, and same-state Continue rollouts."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Protocol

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
    seed: int, max_waits: int = 1,
) -> Result:
    if budget < 3 or not 1 < think_limit < budget or max_waits < 0:
        raise ValueError("Need 1 < think_limit < total budget and max_waits >= 0")
    prefix = list(prompt)
    output: list[int] = []
    events: list[dict] = []
    charged = generated = inserted = 0
    seconds = 0.0
    input_tokens = 0
    waits = 0
    wait_ids = backend.encode(" Wait")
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
                               "reason": "early_think_end", "inserted_ids": wait_ids})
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


def continue_rollouts(
    backend: Backend, prompt: list[int], budget: int, prefix_tokens: int,
    action_tokens: int, seed: int, k: int = 2,
) -> tuple[dict, list[Result]]:
    if not 0 < prefix_tokens < budget or not 0 < action_tokens < budget - prefix_tokens or k < 1:
        raise ValueError("Invalid prefix/action/budget/K")
    shared = backend.generate(prompt, prefix_tokens, seed, stop_on_think_end=True)
    state = {"prefix_ids": shared.ids, "full_context_ids": prompt + shared.ids,
             "prefix_tokens": len(shared.ids),
             "prefix_seconds": shared.seconds, "prefix_reason": shared.reason}
    if shared.reason != "length":
        return state, []  # No unfinished thinking state to continue.
    results = []
    state_prefix = prompt + shared.ids
    for rollout in range(k):
        action = backend.generate(state_prefix, action_tokens, seed + 10000 + rollout)
        remaining = budget - len(shared.ids) - len(action.ids)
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
        output = shared.ids + action.ids + finish_ids
        charged = len(output)
        assert charged <= budget
        results.append(Result(
            output, final_text(backend, output), charged, charged, 0,
            shared.seconds + action.seconds + finish_seconds,
            "continue/" + finish_reason,
            [{"phase": "shared_prefix", "tokens": len(shared.ids),
              "reason": shared.reason, "generated_ids": shared.ids,
              "input_tokens": len(prompt)},
             {"phase": "continue_action", "tokens": len(action.ids),
              "reason": action.reason, "generated_ids": action.ids,
              "input_tokens": len(state_prefix)},
             {"phase": "common_finish", "tokens": len(finish_ids),
              "reason": finish_reason, "generated_ids": finish_ids,
              "input_tokens": finish_input_tokens}],
            len(prompt) + len(state_prefix) + finish_input_tokens,
        ))
    return state, results
