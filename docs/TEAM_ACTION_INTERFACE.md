# Continue on the team's saved states

Budget Forcing remains an independent baseline. This module implements only
Continue. With no controller, use natural completion; with a controller, use
one resumable step. An AR-style terminal finish is also available:

| Entry point | Purpose | Result |
| --- | --- | --- |
| `run_natural_continue(...)` | No controller: run to the model's end | EOS answer, or abstention at the total token budget |
| `run_continue_step(...)` | Let the controller choose another action | A completed answer, or `next_state` with exact tokens and updated cost |
| `run_action(...)` | Compare terminal finishes with AR | Complete outcome after `answer_now` or `think_to_budget` |

Both read the same six core state fields from Bowen's
`states_dev300_b4096.jsonl`: `state_id`, `problem_id`, `prompt_ids`,
`prefix_ids`, `total_budget`, and `spent_tokens`. Continue starts from exact
`prompt_ids + prefix_ids`. Gold is not passed to any action. Historical
`spent_tokens` is charged once. Natural completion may use all remaining
`total_budget - spent_tokens` tokens. A controller step or AR-style terminal
action uses at most
`min(delta, total_budget - spent_tokens - finish_reserve)` tokens before
returning control or entering the common finisher.

## No controller: natural Continue

```python
from sllm_exp.team_actions import ActionProtocol, run_natural_continue

outcome = run_natural_continue(
    backend, state, action="continue", protocol=ActionProtocol(), seed=42,
)
```

This makes one uninterrupted generation from the saved prefix. `</think>`
may occur naturally and the model may proceed into its answer. It stops only
at EOS or the **remaining total token budget**. EOS yields `final_text` and
may leave budget unused. If the budget is exhausted without EOS, the run
abstains (`final_text=null`). There is no forced close, Wait, or automatic
answer phase. `delta` and `finish_reserve` are not used in this mode. Its
outcome format is `natural-continue-v1`.

## AR-style terminal outcome for comparison

```python
from sllm_exp.team_actions import ActionProtocol, run_action

outcome = run_action(
    backend, state, action="continue", protocol=ActionProtocol(),
    seed=42, finish="answer_now",  # or "think_to_budget"
)
```

The action generates naturally through `</think>` until EOS or its allowance.
If it reaches EOS, that answer is the terminal result. At the allowance, the
common finisher either answers at once or extends still-open thinking until
the reserved answer budget. If thinking remains open, it inserts the protocol's
`force_text` (`</think>\n\n` by default); it then samples up to
`answer_max_tokens`. Every generated and inserted token is charged. The
returned `chen-outcome-v1` core fields, default protocol hash, phase seeds,
and finish rules follow AR's `run_action` at commit `a2abdbb`. **The Continue
action itself differs:** AR stops its action at `</think>`, while this Continue
keeps naturally generating an answer. Outcomes and the run manifest mark this
implementation as `natural-continue-v2`. Raw
`final_answer` is null; grade `final_text` separately with the team's v5
scorer. This call always produces a terminal outcome when feasible.

## Resumable transition for a controller

```python
from sllm_exp.team_actions import ActionProtocol, run_continue_step

outcome = run_continue_step(
    backend, state, action="continue", protocol=ActionProtocol(), seed=42,
)
if outcome["next_state"] is not None:
    next_input = outcome["next_state"]  # pass to the controller's next action
```

This call also samples up to the action allowance **without stopping at
`</think>`**. If the model reaches EOS, it returns `done=true`, `final_text`,
and `next_state=null`. If the action cap cuts it off, it returns `done=false`
and a complete `next_state`: the original prompt IDs, extended prefix IDs,
new content-based `state_id`, updated `spent_tokens` and `remaining_tokens`,
and model identity fields. The cutoff may be inside thinking or inside the
answer; the exact partial tokens are retained. Bowen's AR `validate_state`
accepts this `next_state`, although each subsequent action still applies its
own eligibility rules. If no Continue room remains because of
`finish_reserve`, the result is infeasible and carries the unchanged state for
the controller to choose another action.

The step output is `continue-transition-v1`; it adds `next_state` to the
shared cost and trace fields. `intermediate` summarizes the post-action state,
while `next_state` contains the actual IDs needed for replay.

## Command line

Natural completion is the default:

```bash
python -m sllm_exp.run_team_actions \
  --states /path/to/states_dev300_b4096.jsonl \
  --output /path/to/continue_natural.jsonl \
  --mode natural --seeds 42
```

For an AR-style terminal finish:

```bash
python -m sllm_exp.run_team_actions \
  --states /path/to/states_dev300_b4096.jsonl \
  --output /path/to/continue_terminal.jsonl \
  --mode terminal --finish answer_now \
  --delta 512 --finish-reserve 512 --seeds 42
```

For reusable states, change to `--mode step` and use a different output path.
The CLI pins the Qwen3-14B revision in Bowen's state file and records the
source SHA-256 and protocol hash in a manifest. It refuses to overwrite output.
The older BF pilot and its `sllm_exp.controller_actions` runner are separate.
The local backend uses Transformers while AR's main run used SGLang; matching
the contract does not guarantee bitwise identical sampled tokens.
