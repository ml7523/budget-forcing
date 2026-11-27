"""Injection contract for Inki's common prompt/policy on the loaded base model.

This module supplies the hook and accounting checks, not the team's prompt.
"""

from collections.abc import Mapping
from copy import deepcopy
import importlib
import math
from typing import Protocol


class CommonPolicy(Protocol):
    def __call__(self, state: Mapping, backend, *, remaining_budget: int,
                 seed: int, temperature: float, top_p: float, top_k: int) -> Mapping:
        """Return a terminal outcome, charging only work after the supplied state."""
        ...


def policy_name(policy):
    return f"{getattr(policy, '__module__', type(policy).__module__)}:" + getattr(
        policy, "__qualname__", type(policy).__qualname__)


def require_common_policy(policy):
    if not callable(policy):
        raise ValueError("common_policy callback is required for a final outcome; "
                         "pass Inki's policy or use finish=False for action-only debugging")


def load_common_policy(spec):
    """Resolve the explicit CLI hook module:function without choosing a prompt."""
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ValueError("common policy must be specified as module:function")
    module, attribute = spec.split(":")
    if not module or not attribute or not all(part.isidentifier() for part in attribute.split(".")):
        raise ValueError("common policy must be specified as module:function")
    policy = importlib.import_module(module)
    for part in attribute.split("."):
        policy = getattr(policy, part)
    require_common_policy(policy)
    return policy


def invoke_common_policy(policy, state, backend, *, seed, sampling):
    """Pass exact post-action state and validate incremental, not repeated, cost."""
    require_common_policy(policy)
    remaining = state["total_budget"] - state["spent_tokens"]
    if remaining <= 0:
        raise ValueError("Common policy requires remaining budget")
    result = policy(deepcopy(state), backend, remaining_budget=remaining, seed=seed, **sampling)
    if not isinstance(result, Mapping):
        raise ValueError("Common policy must return an outcome mapping")
    result = deepcopy(dict(result))
    required = ("done", "final_answer", "finish_reason", "delta_generated_tokens",
                "delta_inserted_tokens", "delta_charged_tokens", "total_charged_tokens",
                "latency_sec")
    if any(key not in result for key in required):
        raise ValueError("Common policy outcome is missing required answer/accounting fields")
    if result["done"] is not True:
        raise ValueError("Common policy must return a terminal outcome")
    if any(key in result for key in ("gold", "gold_answer", "correct")):
        raise ValueError("Gold/grades do not belong in common policy outcomes")
    if result["final_answer"] is not None and not isinstance(result["final_answer"], str):
        raise ValueError("Common policy final_answer must be text or None")
    if not isinstance(result["finish_reason"], str) or not result["finish_reason"]:
        raise ValueError("Common policy finish_reason must be nonempty text")
    for key in ("state_id", "problem_id"):
        if key in result and result[key] != state[key]:
            raise ValueError(f"Common policy returned a different {key}")
    costs = [result[key] for key in ("delta_generated_tokens", "delta_inserted_tokens",
                                     "delta_charged_tokens", "total_charged_tokens")]
    if any(type(value) is not int or value < 0 for value in costs):
        raise ValueError("Common policy costs must be nonnegative integers")
    generated, inserted, charged, total = costs
    if charged != generated + inserted:
        raise ValueError("Common policy generated/inserted cost does not add up")
    if total != state["spent_tokens"] + charged:
        raise ValueError("Common policy must charge history once and report only incremental deltas")
    if charged > remaining:
        raise ValueError("Common policy exceeded the remaining global budget")
    if result["finish_reason"] == "budget_exhausted" and charged != remaining:
        raise ValueError("Common policy reported budget exhaustion with budget still remaining")
    latency = result["latency_sec"]
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("Common policy latency must be finite and nonnegative")
    traces = result.setdefault("traces", [])
    if not isinstance(traces, list) or any(not isinstance(trace, Mapping) for trace in traces):
        raise ValueError("Common policy traces must be a list of mappings")
    if not traces:
        # Final answer delivery does not require returning the reasoning text.
        traces.append({"phase": "common_policy", "finish_reason": result["finish_reason"],
                       **{key: result[key] for key in required if key.startswith("delta_")}})
    for trace in traces:
        for key, cost_key in (("generated_ids", "delta_generated_tokens"),
                              ("inserted_ids", "delta_inserted_tokens")):
            if key in trace:
                ids = trace[key]
                if (not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids)
                        or len(ids) != trace.get(cost_key)):
                    raise ValueError("Common policy trace token IDs disagree with their cost")
        values = [trace.get(key) for key in ("delta_generated_tokens", "delta_inserted_tokens",
                                             "delta_charged_tokens")]
        if (any(type(v) is not int or v < 0 for v in values) or
                values[2] != values[0] + values[1]):
            raise ValueError("Common policy trace costs do not add up")
    for key in ("delta_generated_tokens", "delta_inserted_tokens", "delta_charged_tokens"):
        if sum(trace[key] for trace in traces) != result[key]:
            raise ValueError("Common policy trace costs disagree with outcome deltas")
    return result
