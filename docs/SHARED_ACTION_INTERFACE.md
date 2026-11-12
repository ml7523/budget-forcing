# Shared-state Continue and Budget Forcing interface

This interface runs **one action from an already saved token-exact state**.
It is separate from the archived 100-question BF/Single pilot and from the
dataset builder. The action never receives the gold answer. New runs use the
shared `math500-v5-wrapped-labels` scorer from `self_consistency`.

## One 14B comparison setup

1. Generate one Qwen3-14B BF16 Single trajectory per problem with the separate
   `shared_state_builder`. Cut it into fixed, immutable `states.jsonl` rows.
2. Feed the **same file and state IDs** to SC Branch and BF/Continue using the
   same 14B checkpoint, tokenizer, runtime, action seeds, action budget and
   action sampling. Compare their **single-step** outcomes; use `--step-only`
   for BF/Continue.
3. Grade terminal outcomes with the same v5 scorer. Keep gold labels out of
   action inputs. For a full-solution Continue/Restart comparison, use
   `answer_now` for both arms.

The shared builder, BF runner and SC Branch runner now default to
`Qwen/Qwen3-14B`. The builder's Single **prefix generation** follows SC's
thinking-mode Single defaults (temperature 0.6, top-p 0.95, top-k 20). The two
action runners use temperature 0.7, top-p 0.9, top-k 20 by default. All methods
receive the identical saved prefix; only the action differs at comparison time.

### Compatibility with self-consistency `67f81a2`

| Item | Shared builder | BF/Continue | SC Branch |
| --- | --- | --- | --- |
| Model default | Qwen3-14B BF16 | Qwen3-14B BF16 | Qwen3-14B BF16 |
| State core | `state_id`, `problem_id`, `prompt_ids`, `prefix_ids`, `total_budget`, `spent_tokens` | Reads those exact IDs and costs | Reads those exact IDs and costs |
| Remaining budget | Writes `remaining_tokens` | Checks it and caps the action by it | Ignores the extra field and recomputes `total_budget - spent_tokens` |
| Model identity | Writes revision, tokenizer fingerprint, generation signature, `quantization="none"` | Checks all present fields | Checks revision, fingerprint and signature; its backend is BF16 |
| Action sampling | Saves prefix-generation settings | Defaults to 0.7/0.9/20 | Defaults to 0.7/0.9/20 |
| One-step output | Not an action | `--step-only` | Runner is single-step |
| Outcome core | Not an action | `status`, `done`, `final_answer`, `finish_reason`, `delta_*`, `total_charged_tokens`, `traces` | Same core fields |
| Gold labels | Separate `labels.jsonl` | `--evaluate --labels ...` reads it outside the action | Can run the state without gold; current `--evaluate` expects inline `gold_answer` |

The common state and outcome **core is compatible**, but the current CLI and
extra metadata are not field-for-field identical. BF additionally reports
before/after budget fields and BF events; SC reports branch-specific fields.
SC's runner has no `--revision` or separate `--labels` flag at this commit.
Its backend still verifies the model revision and software-dependent
`generation_signature` against the saved state. Use the same installed
Transformers and PyTorch versions for collection and actions so that check
can pass. These remaining differences are recorded here in the BF repository;
the builder itself remains independent of action implementations.

## Input state

Pass a Python mapping to `run_action`, or one JSON object per line to
`python -m sllm_exp.run_shared_states --states ...`. The six required fields are:

| Field | Type | Meaning |
| --- | --- | --- |
| `state_id` | nonempty string | Stable identifier of this exact prefix and its cost |
| `problem_id` | string or integer | Problem identifier |
| `prompt_ids` | nonempty list of integer token IDs | Exact chat prompt fed to the model |
| `prefix_ids` | list of integer token IDs | Generated output retained in the current context |
| `total_budget` | positive integer | Global cap on charged **new/output** tokens for this path |
| `spent_tokens` | integer | Historical cost before this action, including earlier discarded and inserted tokens |

`0 <= len(prefix_ids) <= spent_tokens <= total_budget` must hold. Prompt tokens
are prefill context and do not reduce this new-token budget. The optional
`remaining_tokens` must equal `total_budget - spent_tokens` when provided.
For a Single-generated prefix, `spent_tokens == len(prefix_ids)`. After BF or
Branch, historical rejected or discarded tokens may make `spent_tokens` larger.

Example (token IDs are illustrative):

```json
{
  "state_id": "s001",
  "problem_id": "math_123",
  "prompt_ids": [101, 102],
  "prefix_ids": [201, 202, 203],
  "total_budget": 2048,
  "spent_tokens": 512,
  "remaining_tokens": 1536,
  "question": "What is 6 times 7?",
  "enable_thinking": true,
  "has_thinking_end": false,
  "model_name": "Qwen/Qwen3-14B",
  "quantization": "none",
  "model_revision": "<pinned model commit>",
  "tokenizer_fingerprint": "<sha256>",
  "generation_signature": "<sha256>"
}
```

The model name, revision, tokenizer fingerprint, generation signature,
quantization mode, thinking mode, and `has_thinking_end` are checked when
present. `question` helps the shared answer extractor. The state builder also
records the original Single sampling settings, source trajectory and cut
position; the action runner uses an explicit **action** sampling protocol.
The action input is copied and is never mutated.

## Action call and budget

```python
from sllm_exp.controller_actions import run_action

outcome = run_action(
    backend, state, action="budget_forcing",
    protocol={
        "action_budget": 512,
        "max_waits": 1,
        "finish": False,
        "temperature": 0.7, "top_p": 0.9, "top_k": 20,
    },
    seed=43,
)
```

Choose `action="continue"` or `action="budget_forcing"` (`"bf"` alias).
`action_budget` is the requested incremental allowance. Continue uses:

```text
remaining_before = total_budget - spent_tokens
allocated_action_budget = min(action_budget, remaining_before - finish_reserve)
```

Continue returns `status="infeasible"` when the allocation is below one token
or the prefix already contains a thinking end or EOS. Otherwise it extends
the exact `prompt_ids + prefix_ids`, suppressing `</think>` and EOS until the
allocation is filled. The default reserve is 512 tokens and must cover the
closing text plus at least one answer token. With `finish=True`, Continue
appends `</think>\n\n` and generates up to the remaining budget after insertion,
with a default answer cap of 1024. The answer generation seed is
`(seed + 100000) % 2**32`. Set `finish=False` or `--step-only` to return the
intermediate state without generating an answer.

BF allocates `min(action_budget, remaining_before)`. It may reject a generated
`</think>`, insert ` Wait`, and insert a final `</think>`. Its optional finisher
naturally continues with the remaining allowance. Every generated, rejected
and inserted token counts toward the budget.

The CLI defaults for **action** sampling are temperature 0.7, top-p 0.9,
top-k 20, matching the team's SC Branch runner. These differ from the
Single dataset builder's 0.6/0.95/20 *prefix-generation* settings.

## Output outcome

`run_action` returns a dictionary; the CLI writes one JSON object per
`state_id` and rollout seed. A simplified BF single-step outcome is:

```json
{
  "state_id": "s001",
  "problem_id": "math_123",
  "action": "budget_forcing",
  "status": "ok",
  "done": false,
  "final_answer": null,
  "finish_reason": "action_step_complete",
  "total_budget": 2048,
  "spent_tokens_before_action": 512,
  "remaining_tokens_before_action": 1536,
  "allocated_action_budget": 512,
  "delta_generated_tokens": 3,
  "delta_inserted_tokens": 2,
  "delta_charged_tokens": 5,
  "total_charged_tokens": 517,
  "remaining_tokens_after_action": 1531,
  "remaining_tokens_after_rollout": 1531,
  "traces": [{"phase": "budget_forcing_action", "prefix_ids": [201, 202, 203, 301, 302, 888, 999]}],
  "events": []
}
```

`traces` above is abbreviated. BF traces include the complete retained
`prefix_ids`, generated and inserted IDs, phase, stop reason and per-phase
cost. BF `events` also records rejected closing tokens and inserted controls.
`status` can be `ok` or `infeasible`; `done=false` means the controller may
choose another action. A missing answer at budget exhaustion is a terminal
abstention, not a guessed answer. With the common finisher enabled,
`delta_*` and `total_charged_tokens` include both phases;
`remaining_tokens_after_action` is the balance **before** that finisher and
`remaining_tokens_after_rollout` is the final balance.

The accounting invariants are:

```text
delta_charged_tokens = delta_generated_tokens + delta_inserted_tokens
total_charged_tokens = spent_tokens_before_action + delta_charged_tokens
remaining_tokens_after_rollout = total_budget - total_charged_tokens >= 0
```

For a successful Continue step, `intermediate` is the full next state,
including the new `state_id`, `parent_state_id`, original prompt, retained
prefix, and updated spending. It represents the action boundary even when
the rollout then answers. For BF, construct the next state from the last
trace's retained `prefix_ids` and the outcome's `total_charged_tokens`.
The discarded BF tokens still count toward spending.

Continue outcomes use Bowen's `outcome_id`, `finish`, `final_text` and
phase-based `traces` fields. The traces contain token IDs for `action`,
`forced_insert`, and `answer`. The output includes the action and finish
charges separately. `done` reports completion of the rollout,
`answer_generation_reason` reports why answer generation stopped, and
`answer_extracted` reports whether the v5 scorer found an answer.
`raw_answer_text` preserves the answer decode with special tokens.

## Files from the CLI

`--output path/outcomes.jsonl` creates outcomes, `path/outcomes.manifest.json`
and `path/outcomes.summary.json`. `--evaluate --labels path/labels.jsonl`
also creates `path/outcomes.graded.jsonl`. The labels file contains
`state_id` and `gold_answer`; labels are used only for grading. Continue
grades join to outcomes by `outcome_id`. Accuracy is calculated over scored
terminal outcomes, including abstentions. Answer coverage is the fraction
of successful terminal rollouts with an extracted answer. The manifest
records source hashes, model identity, sampling, the Continue token
suppression policy, and the actual finish configuration.

Use the Qwen3-14B command in the README with the same input state IDs and
rollout seeds as Restart. Pair `answer_now` outcomes by
`(state_id, seed, finish)`. For Bowen's `adaptive_restart.grade_outcomes`,
place the Continue outcomes at `<run_dir>/outcomes.jsonl`, pass the original
`--states`, and supply `--problems` with `uid`, `question`, and `gold` per
problem. Each `uid` must match the corresponding state's `problem_id`.
