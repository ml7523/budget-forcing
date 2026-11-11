# Resumable Continue action

Budget Forcing is an independent baseline. This module implements only the
controller's **Continue** transition. It reads Bowen's saved
`states_dev300_b4096.jsonl` without changing it.

```python
from sllm_exp.team_actions import ActionProtocol, run_action

outcome = run_action(
    backend, state, action="continue", protocol=ActionProtocol(), seed=42,
)
if outcome["next_state"] is not None:
    # Pass the full token-exact state to whichever action the controller picks.
    next_input = outcome["next_state"]
```

The input uses the same six core fields as Bowen's state:
`state_id`, `problem_id`, `prompt_ids`, `prefix_ids`, `total_budget`, and
`spent_tokens`. Continue feeds the exact `prompt_ids + prefix_ids` to the model
and samples up to `min(delta, total_budget - spent_tokens - finish_reserve)`
new tokens. The reserve leaves room for a later Stop/answer action. No token
is inserted or discarded, and historical cost is not charged twice.

Continue does **not** stop at `</think>`: a model can naturally enter its
answer channel and finish within this action. If it emits EOS, the outcome has
`done=true`, `final_text` from the answer channel, and `next_state=null`.
The v5 scorer can grade `final_text` separately; `final_answer` remains null
in the raw action outcome.

If the action allowance cuts generation before EOS, the outcome has
`done=false`, `finish_reason="action_limit"`, and a complete `next_state` with
the original prompt IDs, extended prefix IDs, updated `spent_tokens`,
`remaining_tokens`, model identity, and a new content-based `state_id`.
This works even if the cutoff happens partway through the answer. Another
action can consume `next_state` directly. If the reserved amount leaves no
room for Continue, it returns `status="infeasible"` and the unchanged state for
the controller to choose another action.

The outcome retains the shared accounting fields: `delta_generated_tokens`,
`delta_inserted_tokens` (always zero), `delta_charged_tokens`, and
`total_charged_tokens`. `intermediate` gives the post-action state ID, cost,
and context lengths; `next_state` carries the complete reusable token IDs.
The exact generated IDs are also in `traces`. Its format is
`continue-transition-v1`. Bowen's current AR `run_action` produces a terminal
outcome with a common finisher and only lengths in `intermediate`; this
resumable transition therefore needs the controller to read `next_state`.

## Run on saved states

```bash
python -m sllm_exp.run_team_actions \
  --states /path/to/states_dev300_b4096.jsonl \
  --output /path/to/continue_transitions.jsonl \
  --delta 512 --finish-reserve 512 --seeds 42
```

The CLI pins the Qwen3-14B revision in Bowen's state file and records the
source SHA-256 and protocol hash in a manifest. The older BF pilot and its
`sllm_exp.controller_actions` runner remain separate. The local backend uses
Transformers; Bowen's AR run used SGLang, so the token budget and state schema
can match without guaranteeing identical sampled tokens.
