# Shared-state Continue and Budget Forcing interface

The delivered entry executes one action from an immutable saved state, then
calls the team's injected common policy to return a **final-answer outcome**.
See [the Chen handoff](CHEN_CONTINUE_BF_HANDOFF.md) for the integration example
and callback contract. Inki will supply the common prompt/policy; this repository
provides the hook and accounting checks, without a replacement prompt.

## State and model

The six required fields are:

| Field | Meaning |
| --- | --- |
| `state_id` | Nonempty identifier of this exact prefix and its cost |
| `problem_id` | String or integer problem identifier |
| `prompt_ids` | Nonempty list of original prompt token IDs |
| `prefix_ids` | Exact generated token IDs retained in context |
| `total_budget` | Positive global generated/control-token cap |
| `spent_tokens` | Historical cost, including earlier rejected and inserted tokens |

`0 <= len(prefix_ids) <= spent_tokens <= total_budget` must hold. Optional
`remaining_tokens` must equal `total_budget - spent_tokens`. Original prompt
length is not deducted from the generation budget. The input is never mutated.
The optional model name, revision, tokenizer fingerprint, generation signature,
quantization and thinking metadata are checked against the backend.

Use the same state file, checkpoint, tokenizer and software versions as the
Branch runner and shared state builder. Default model is Qwen3-14B BF16.
Default **action** sampling is 0.7/0.9/20 with seed 43, independently of the
Single prefix builder's 0.6/0.95/20 settings. Pass explicit sampling if the team
chooses different settings. Gold labels remain outside action and policy inputs.

Both native `HFBackend` and the existing SC Transformers backend are supported.
`HFBackend.from_backend` reuses the already loaded model and tokenizer, without
calling a model constructor. The common policy receives the original backend,
so all stages can use one loaded model. Other inference engines need an adapter.

## Action and final completion

```python
from sllm_exp.controller_actions import continue_action, budget_forcing_action

# common_policy is the callable supplied by Inki, not a built-in prompt.
result = continue_action(state, backend, action_budget=512, seed=43,
                         temperature=0.6, top_p=0.95, top_k=20,
                         common_policy=common_policy)
answer = result["final_answer"]

# Debug just the action stage without the common-policy dependency.
step = budget_forcing_action(state, backend, action_budget=512, finish=False)
```

Direct calls take `(state, backend, *, action_budget, seed=43, temperature,
top_p, top_k, finish=True, common_policy=None)`. BF also accepts `max_waits=1`.
The dispatcher takes `run_action(state, backend, action="continue", ...)` or
`action="budget_forcing"` / `"bf"`. The old backend-first argument order and
`protocol` mapping remain accepted; explicit flat arguments take precedence.

Both actions allocate `min(action_budget, total_budget - spent_tokens)`.
There is no answer reserve. Continue naturally generates up to that cap,
allowing `</think>` and EOS, without a forced thinking duration or closing prompt.
An existing `</think>` permits continuing the answer. BF retains its own Wait
and closing-token intervention, charging generated, rejected and inserted tokens.

After the action, the wrapper calls `common_policy` with the exact retained
prefix, updated cumulative spending and remaining global budget. It does not
force `</think>`, impose a 1024-token answer cap, or choose a common prompt.
The injected policy is responsible for its prompt, stopping and extraction.
All newly inserted prompt/control tokens must be charged as well as generation.
For total=4096, historical=1024 and actual action cost=512, the policy receives
spent=1536 and remaining=2560. Earlier natural EOS can leave unused budget;
there is no obligation to pad a completed answer to the cap.

Default full mode requires an explicit callable, failing before action generation
if it is absent. EOS or global-budget exhaustion terminates without another
policy call. Already-ended prefixes and zero-balance inputs are infeasible
without generation. Incomplete answers may return `None` as terminal abstentions.
BF additionally reports malformed thinking state as a terminal protocol failure.

## Common policy boundary

The protocol is declared in `sllm_exp/common_policy.py`:

```python
common_policy(state, backend, *, remaining_budget, seed, temperature, top_p, top_k)
```

The policy receives a private copy of the post-action state and the original
backend. It returns a mapping with these required fields:

| Field | Meaning |
| --- | --- |
| `done` | Must be `True` |
| `final_answer` | Extracted answer string, or `None` |
| `finish_reason` | Nonempty reason, e.g. `eos` or `budget_exhausted` |
| `delta_generated_tokens` | All tokens generated during the common policy |
| `delta_inserted_tokens` | Its added prompt/control tokens |
| `delta_charged_tokens` | Sum of its generated and inserted costs |
| `total_charged_tokens` | Incoming `spent_tokens` plus its incremental cost |
| `latency_sec` | Finite nonnegative stage duration |

Costs are nonnegative integers and cannot exceed the remainder. Reporting
`budget_exhausted` requires using the full remainder. Optional `state_id` and
`problem_id` must identify the supplied post-action state. Gold and grades do
not belong in this result. Optional `final_text`, `raw_answer_text` and
`policy_metadata` can record answer text and the actual prompt version/settings.
The same seed and sampling are forwarded; the policy owns any internal phase
schedule, which should be recorded explicitly.

Reasoning text is not required. Optional `traces` must contain incremental cost
fields summing to policy deltas; supplied generated/inserted ID lists must match
those costs. Without traces, the wrapper records a cost-only policy trace.

## Outcome, accounting and grading

Outcomes retain the shared core `state_id`, `problem_id`, `action`, `status`,
`done`, `final_answer`, `finish_reason`, three `delta_*` costs,
`total_charged_tokens`, and `traces`. Full-mode costs include both stages:

```text
delta_charged_tokens = delta_generated_tokens + delta_inserted_tokens
total_charged_tokens = spent_tokens_before_action + delta_charged_tokens
remaining_tokens_after_rollout = total_budget - total_charged_tokens >= 0
```

`intermediate` is the exact post-action state, including its new `state_id`,
`parent_state_id`, prompt, retained prefix and updated spending. It excludes gold.
`remaining_tokens_after_action` records that boundary; the final remainder is
`remaining_tokens_after_rollout`. Complete rollouts have `done=True` and
`next_state=None`. Debug-only steps may return a legal `next_state`.

Action traces include full retained prefix, generated/inserted IDs, thinking/EOS
flags, candidate answer and costs. BF events additionally record rejected closing
tokens and Wait. Policy traces follow the callback contract, so they need not
include reasoning text. The final answer comes from the policy if it runs,
even when the action trace contains an earlier candidate.

Continue uses `chen-outcome-v2`, `finish="common_policy"` (or `"step_only"`),
an `outcome_id`, and the protocol hash. Do not mix this natural-Continue contract
with older forced-thinking outcomes. The separate `team_actions` protocols and
archived BF/Single baseline are unchanged. SC Branch's existing single-step
entry is a building block; final-solution comparisons require applying the same
team common policy to every method, including the corresponding Branch wrapper.

## CLI

`python -m sllm_exp.run_shared_states` defaults to full completion and requires
`--common-policy MODULE:FUNCTION`. That module is supplied by the team; it is not
bundled here. `--step-only` explicitly selects action-only debugging. The old
`--finish-reserve` warns and is ignored. The old Continue-specific forced-answer
options are removed because prompt and generation rules now belong to the policy.

`--output path/outcomes.jsonl` also writes a manifest and summary.
`--evaluate --labels path/labels.jsonl` writes separate terminal grades; Continue
requires separate labels. Original states and existing outputs are not overwritten.
Use `outcome_id` to join Continue grades and `(state_id, seed, finish)` to pair
rollouts. Nonterminal steps do not count as full-solution accuracy observations.
Manifest records input and code hashes, model identity, sampling, natural
Continue policy, callback name and actual completion mode. Record the external
policy's prompt/version in its `policy_metadata` as well for reproducibility.
