# Team state → Continue / Budget Forcing actions

This entry point follows Bowen's `adaptive_restart/actions.py` interface at
commit `a2abdbb` for the shared state, action allowance, answer finisher, core
outcome fields, and `ActionProtocol` defaults/hash. It reads the existing
`states_dev300_b4096.jsonl`; it does not generate or modify that dataset.

```python
from sllm_exp.team_actions import ActionProtocol, run_action

outcome = run_action(
    backend, state, action="continue", protocol=ActionProtocol(),
    seed=42, finish="answer_now",
)
```

`action="budget_forcing"` uses the same call. The state requires the exact
`state_id`, `problem_id`, `prompt_ids`, `prefix_ids`, `total_budget`, and
`spent_tokens` fields. `prompt_ids + prefix_ids` is the exact Continue context.
Historical `spent_tokens` is charged once, even if it includes discarded work.
The action receives no gold label and does not mutate the state.

The common action allowance is
`min(delta, total_budget - spent_tokens - finish_reserve)`. If it is below one,
the action is infeasible. Continue samples thinking until the allowance or
`</think>`. BF uses the same allowance and may reject an early sampled
`</think>`, insert ` Wait`, and continue thinking once. The rejected token and
inserted Wait both count against the allowance. BF does **not** force close at
the end of its action phase; both methods then use the same finisher.

`answer_now` finishes immediately after the action. `think_to_budget` first
extends open thinking until `finish_reserve` tokens remain. If thinking is still
open, the finisher inserts the protocol's `force_text` (`</think>\n\n` by
default), then samples up to `answer_max_tokens` using the available budget.
All generated and inserted tokens count toward `total_budget`.

The raw outcome uses AR's `chen-outcome-v1` core: `status`, `done`,
`final_answer`, `final_text`, `finish_reason`, `delta_generated_tokens`,
`delta_inserted_tokens`, `delta_charged_tokens`, `total_charged_tokens`,
`intermediate`, and `traces`, plus identity and protocol fields. As in AR's raw
outcomes, `final_answer` is null; grade `final_text` **separately** with the
team's v5 scorer. BF's traces also record rejected close IDs and inserted Wait
IDs. `intermediate` records the post-action cost and context lengths.

## Running Bowen's saved states

From this repository, on a machine that can load the 14B model:

```bash
python -m sllm_exp.run_team_actions \
  --states /path/to/states_dev300_b4096.jsonl \
  --output /path/to/bf_outcomes.jsonl \
  --action budget_forcing --finish answer_now \
  --delta 512 --finish-reserve 512 --seeds 42
```

Use `--action continue` for the common Continue baseline. The CLI pins the
Qwen3-14B revision recorded in Bowen's state file. It writes one JSONL outcome
per state and seed plus a manifest containing the state-file SHA-256 and
protocol hash. It refuses to overwrite existing output files.

The previous `sllm_exp.controller_actions` and `run_shared_states` interfaces
remain for the earlier BF pilot. Their action cap and natural finisher differ;
use `run_team_actions` for the team comparison. This implementation uses a
Transformers backend while AR's main run used SGLang, so identical rules and
seed derivation do not guarantee bitwise identical sampled tokens. Run BF16
without quantization for model-level comparability.
