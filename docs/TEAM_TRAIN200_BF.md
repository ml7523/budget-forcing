# Qwen3-14B Budget Forcing on the fixed MATH train 200

This report covers the three complete BF runs on the team's fixed 200 original
MATH train questions in `data/shared_baseline_train200_v1`. It is separate from
the earlier Qwen3-0.6B MATH-500 pilot. Each budget uses the same 200 UIDs and
question order; results are aligned by UID. The two-question pilot is excluded.

## Setup

- Model: `Qwen/Qwen3-14B`, revision
  `40c069824f4251a91eefaf281ebe4c544efd3e18`, BF16, thinking enabled.
- Engine: vLLM 0.11.0 on one L40S, batch size 2, prefix caching enabled.
- Sampling: temperature 0.6, top-p 0.95, top-k 20, seed 42.
- Scoring: the team's Math-Verify v5 wrapped-label scorer.
- BF policy: at most three rejected `</think>` closes, each followed by an
  inserted `Wait`; thinking is capped at 75% of the total budget. The remaining
  tokens are available for the final answer.
- Budget: generated thinking and answer tokens, rejected closes, and inserted
  control tokens are charged. Input prompt tokens are excluded.

## Complete results

| Total budget | Correct | Accuracy | Mean charged tokens | Mean request latency | Scorable answers | Answer-stage cap hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 15/200 | 7.5% | 979.01 | 44.34 s | 17/200 | 136/200 (68.0%) |
| 2,048 | 57/200 | 28.5% | 1,822.42 | 90.30 s | 58/200 | 75/200 (37.5%) |
| 4,096 | 105/200 | 52.5% | 2,844.49 | 156.50 s | 107/200 | 27/200 (13.5%) |

`answer_truncation_rate` records an answer generation call ending at its token
cap. A cap hit does not by itself establish that the answer text is semantically
incomplete. Mean request latency spans the first BF engine submission through
its final observed engine output, including BF calls and the gaps between them;
it excludes model loading and grading. These are not GPU-hours.

## First thinking pass and Wait interventions

The first thinking pass reserves one token for a forced `</think>` if necessary.
The table counts first passes that reached that limit without a natural close,
and how many questions received each number of inserted `Wait` tokens across
the full BF rollout.

| Total budget | First-pass generation limit | First pass hit limit | 0 Wait | 1 Wait | 2 Wait | 3 Wait |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 767 | 181/200 (90.5%) | 181 | 7 | 10 | 2 |
| 2,048 | 1,535 | 115/200 (57.5%) | 115 | 14 | 16 | 55 |
| 4,096 | 3,071 | 73/200 (36.5%) | 73 | 8 | 4 | 115 |

At the smaller budget, most questions reached the first thinking limit before
the model tried to close its thinking, so no `Wait` was inserted. Larger budgets
gave more questions room to attempt an early close and receive BF interventions.
These counts describe the runs; they do not isolate a causal effect of `Wait`
from the simultaneous change in budget. A fixed-budget ablation would be needed
for that claim. A model-generated word `Wait` is not counted as an intervention.

## Reproduction and artifacts

Run instructions and accounting definitions are in the
[README](../README.md#fixed-shared-200-problem-bf-baseline). The Modal launcher
is [`scripts/modal_bf_team.py`](../scripts/modal_bf_team.py). Each directory
below includes `summary.json`, per-question `results.jsonl`, CSV metrics,
provenance, and runtime details:

- [B=1,024](../results/modal_bf_team/bf_team_30df231fced09e86)
- [B=2,048](../results/modal_bf_team/bf_team_7b3c5e480d53f1f9)
- [B=4,096](../results/modal_bf_team/bf_team_74445b7b72e3471d)

All three `summary.json` files have `complete: true` and `problems: 200`.
