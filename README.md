# Budget Forcing and Continue pilots

For Chen's Continue/BF delivery, start with
[docs/CHEN_CONTINUE_BF_HANDOFF.md](docs/CHEN_CONTINUE_BF_HANDOFF.md). It uses
`sllm_exp.controller_actions`, shares Branch's loaded model, and defaults to
an action followed by the injected common policy and a final-answer outcome.
Inki will supply the common prompt/policy; the callable hook is ready here.

For natural completion, terminal finish, and resumable Continue on Bowen's shared `states_dev300_b4096.jsonl`,
see [docs/TEAM_ACTION_INTERFACE.md](docs/TEAM_ACTION_INTERFACE.md). The BF pilot
remains an independent baseline.

This directory contains Yuetong Lin's Budget Forcing (BF) baseline and a
same-state Continue-only K=2 pilot for the Group 10 test-time-compute project.
The 100-question paired BF/Single GPU pilot is documented in
[`BUDGET_FORCING_REPORT.md`](BUDGET_FORCING_REPORT.md). The provided dataset is the official
MATH-500 **test** JSONL (500 rows), pinned to HuggingFaceH4 commit
`6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and SHA-256
`35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`.
Source: <https://huggingface.co/datasets/HuggingFaceH4/MATH-500>.

## Share this method with CACTest

CACTest currently uses **Git submodules**. Keep this directory as an
independent Git repository during development. The private GitHub repository
`ml7523/budget-forcing` is the configured `origin`; push local `main` changes
there first:

```bash
cd /path/to/project/budget_forcing
git remote -v
git push -u origin main
```

To share a reviewed snapshot, start from the latest CACTest `main` and add
this method as a submodule on a branch. A contributor with CACTest write
access can push the branch and open a pull request; otherwise use a fork or
ask a teammate to add it. Team members will need access to the private BF
repository as well as CACTest.

```bash
cd /path/to/project/CACTest
git pull --ff-only origin main
git switch -c add-budget-forcing
git submodule add https://github.com/ml7523/budget-forcing.git budget_forcing
git add .gitmodules budget_forcing
git commit -m "Add Budget Forcing submodule"
git push -u origin add-budget-forcing
```

After BF changes are pushed to its own repository, update the submodule
pointer on a new CACTest branch and commit it. Do not develop inside the
parent checkout without pushing the BF commit first.

## Important experiment boundaries

- The existing teammate report used **Qwen3-0.6B**, indices **10–109**,
  seed `42 + absolute_index`, thinking mode, temperature 0.6, top-p 0.95,
  top-k 20, and a custom `math500-v4-coordinate-spans` scorer. `prompt.txt`
  now reproduces the user message from `SC_BF_ALIGNMENT_HANDOFF.md`; the
  backend uses the same chat-template and tokenization calls. The
  [`self_consistency`](https://github.com/muyun-yang/self-consistency)
  repository supplied the **actual** `math500-v4-coordinate-spans` extractor, voter and
  scorer for the archived pilot. Its evaluator file hashes were recorded in every
  BF run. The archived v4 CSVs were checked offline: 57/100 Single, 40/100 SC,
  0 per-question extraction/vote/correctness mismatches; the Single rows also
  have 0 mismatches through BF's scoring entry point. BF grades the complete
  clean decoded response after confirming that thinking ended, as SC does.
- **New runs require SC's `math500-v5-wrapped-labels` scorer.** The BF scoring
  adapter checks the version and fails if its sibling SC checkout is still v4.
  The original pilot JSONL remains v4. Offline v5 rescoring is saved separately
  under `results/v5_rescore/`: BF 59/100 and Single 52/100, with no new model
  generation. The v5 change affects BF indices 92 and 108 only.
- The historical runs used Transformers 5.20.2, which is pinned here. Their
  model revision was not pinned, and this new BF method makes additional
  generation calls, so a matching per-question seed does not imply identical
  random trajectories. New runs should pass `--revision` with a model commit.
- Never tune BF's think limit or Wait count on indices 10–109. The default
  smoke slice is 0–4. These are still MATH-500 test questions, so exclude
  them from any later full-500 held-out evaluation. For a rigorous final
  experiment, tune on a disjoint development dataset instead.
- `K=2` below means **two Continue rollouts from one identical partial state**.
  It does not implement the group's Branch, Restart, Verify, Stop, or learned
  controller. Those require shared action and evaluator code.
- Coupon codes and cloud credentials belong in Google Cloud Billing, never
  in this repository.

## Shared truncated-state action interface

The complete input state, protocol, output outcome and token-cost contract is
documented in [`docs/SHARED_ACTION_INTERFACE.md`](docs/SHARED_ACTION_INTERFACE.md).
That document also lists the exact compatibility and remaining CLI differences
with SC Branch and the separate 14B `shared_state_builder`.

The team supplies a JSONL file of **already generated, immutable** states.
Each row needs `state_id`, `problem_id`, exact `prompt_ids` and `prefix_ids`,
`total_budget`, and `spent_tokens`. Optional `question`, model/tokenizer
provenance and generation settings are supported. Continue grading reads gold
from a separate labels file. A minimal
state looks like:

```json
{"state_id":"s001","problem_id":"math_123","prompt_ids":[1,2],"prefix_ids":[3,4],"total_budget":2048,"spent_tokens":512,"remaining_tokens":1536}
```

The two short ID lists above are only a schema illustration; real IDs must
come from the same checkpoint, tokenizer, chat template, and thinking mode.
`spent_tokens` includes all earlier generated, discarded, and inserted tokens,
so it may exceed `len(prefix_ids)`. The action never regenerates that prefix.

```python
from sllm_exp.controller_actions import continue_action, budget_forcing_action

# common_policy is the shared callable supplied by Inki.
finished = continue_action(state, backend, action_budget=512, seed=43,
                           temperature=0.6, top_p=0.95, top_k=20,
                           common_policy=common_policy)
answer = finished["final_answer"]

# Action-only debugging does not require a common policy.
step = budget_forcing_action(state, backend, action_budget=512, seed=43,
                             max_waits=1, finish=False)
```

Continue naturally generates up to its action cap, allowing `</think>` and EOS.
Both actions allocate `min(action_budget, total_budget - spent_tokens)` with
no advance answer reserve. The wrapper passes the exact post-action state and
remaining budget to the injected common policy, using the same loaded backend.
Final costs include both stages and any inserted prompt/control tokens.
If generation already reaches EOS or exhausts the budget, no second policy call
is made. Full mode defaults to `finish=True`; missing a policy raises an error
before generation. Use `finish=False` or `--step-only` for action-only debugging.

Run Qwen3-14B BF16 from the repository root using the same state file, model
revision and rollout seeds as the Restart run. The example uses Bowen's
reference model revision and sampling settings. The callback path below is a
placeholder for the module Inki will provide; replace it before a full run.

```bash
python -m sllm_exp.run_shared_states \
  --states shared/states.jsonl --labels shared/labels.jsonl --evaluate \
  --output runs/continue14b/outcomes.jsonl \
  --model-name Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --action continue --action-budget 512 \
  --common-policy your_team.common_policy:finish \
  --temperature 0.6 --top-p 0.95 --top-k 20 --rollout-seeds 43 44
```

The output directory contains outcomes, optional terminal grades, a manifest
and a summary. The injected policy owns the shared prompt and answer generation;
there is no built-in forced-close prompt or 1024-token answer cap. Use `outcome_id`
to join Continue grades and
`(state_id, seed, finish)` to pair action results. A step-only `done=false` row is
not a full-solution accuracy observation. The manifest records the actual
protocol; the runner requires new output paths for each run. The separate
`team_actions` module remains the AR-style/natural Continue implementation.

## Set up on a CUDA GPU VM

Use a GCP G2 L4 VM for Qwen3-0.6B BF16 alignment. The proposed Qwen3-14B
4-bit follow-up can also be piloted on L4 using `--quantization bnb4` and
`requirements-4bit.txt`; check VRAM with `nvidia-smi` first. A100 BF16 is a
separate 14B setup. Do not compare BF16 and 4-bit as if only the method
changed. The completed pilot used Debian 13 with the Google GPU driver
installer. Use at least 100GB of disk and verify the driver before installing
CUDA-enabled PyTorch:

```bash
nvidia-smi
cd /path/to/project/budget_forcing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.cuda.is_available())'
python -m sllm_exp.run --check-data
python -m unittest discover -s tests -v
```

If the VM image already has CUDA-enabled PyTorch, check that `torch.cuda.is_available()`
is true after installing requirements. Clone **self_consistency and
budget_forcing** as sibling directories on the VM, or initialize both
submodules in CACTest. The SC repository is private and requires its own
access. `--sc-repo` can point to another checkout if needed; record the exact
evaluator version and source hashes.

## Run: small pilot first

These commands run **model inference and incur GPU charges**. Start on five
questions and inspect `summary.json` and `results.jsonl` before a 100-question
run. The default prompt is `prompt.txt`; `--prompt-file` can override it.
Output directories are resumable only with identical settings. Indices 0–4
are **code smoke tests only**; do not choose BF parameters from their scores.

```bash
python -m sllm_exp.run --method bf --model Qwen/Qwen3-0.6B \
  --start-index 0 --num-problems 5 \
  --budget 2048 --think-limit 1536 --max-waits 3 --wait-text Wait \
  --output runs/bf_dev5

python -m sllm_exp.run --method continue --model Qwen/Qwen3-0.6B \
  --start-index 0 --num-problems 5 \
  --budget 2048 --prefix-tokens 512 --action-tokens 512 --k 2 \
  --output runs/continue_v2_dev5
```

### Fixed shared 200-problem BF baseline

`--dataset-dir data/shared_baseline_train200_v1` selects the team's fixed
MATH train questions in `problems.jsonl` order. The loader verifies the package
checksums, the gold-free input rows, UIDs, and stored prompt IDs. Before any
generation, it also checks that Qwen3-14B renders exactly the supplied
`prompts_nogold.jsonl` token IDs. The dataset protocol supplies the pinned
model revision; a conflicting model, revision, seed, quantization, prompt, or
budget is rejected. Gold is passed only to the scorer.

On a BF16-capable GPU, after installing requirements and making the v5 SC
scorer checkout available, run each frozen budget in a separate output folder:

```bash
for budget in 1024 2048 4096; do
  python -m sllm_exp.run \
    --dataset-dir data/shared_baseline_train200_v1 \
    --sc-repo ../self_consistency --method bf \
    --start-index 0 --num-problems 200 \
    --budget "$budget" --think-limit "$((budget * 3 / 4))" \
    --max-waits 3 --wait-text Wait \
    --output "runs/bf_train200_b${budget}"
done
```

The 75% thinking limit and up to three rejected closes above are the current
BF baseline policy. Freeze it with the team
before reporting the 200-problem scores. The budget includes thinking,
answering, rejected generated closes, and inserted control tokens; prompt
tokens are logged separately. Use `charged_tokens` for actual token cost and
`seconds` for model-generation latency. The dataset directory is versioned in
this repository. The Modal launcher uploads its verified contents with each run.

#### Modal/vLLM runner and SC-aligned measurements

`scripts/modal_bf_team.py` runs the same BF intervention on Modal with the
team's pinned Qwen3-14B BF16 revision, vLLM 0.11.0, L40S, batch size 2,
prefix caching, and v5 scorer. It uses the same original 200 questions and
1024/2048/4096 total generated-token budgets as SC. The `--plan-only` command
checks the local dataset and prints the run ID without starting a GPU function:

```bash
python -m pip install modal
modal setup
modal run scripts/modal_bf_team.py --total-budget 1024 --plan-only
modal run --detach scripts/modal_bf_team.py --total-budget 1024
modal run --detach scripts/modal_bf_team.py --total-budget 2048
modal run --detach scripts/modal_bf_team.py --total-budget 4096
```

The launcher expects the SC scorer checkout at `../self_consistency` (or set
`BF_SC_REPO`). Each budget has its own run ID and Modal Volume checkpoints.
For a smaller GPU pilot, use `--num-problems 2`; do not compare its accuracy
with the complete SC results. Later, download a run with
`modal run scripts/modal_bf_team.py --download-run RUN_ID` and check
`summary.json` has `complete: true` for the 200-question result.

The BF runner writes per-question `results.jsonl`, compact `results.csv`,
`summary.json`, `manifest.json`, package/runtime details, batch timings, and
dataset checksums. `charged_tokens` counts all generated tokens (including
rejected `</think>` and inferred hidden stop tokens) plus inserted `Wait` and
forced `</think>`; the original prompt is excluded. `request_latency_seconds`
spans the first batch submission to the final observed vLLM engine output for
that question, including every BF thinking/answer call and time between them.
This follows SC's engine-step timing and excludes model load and grading.
For scoring, the Modal runner calls the same v5 extraction, mathematical vote,
and equivalence functions as SC on the visible generated response. An inferred
hidden EOS is charged but is not appended to the text passed to the scorer.
`total_recorded_engine_batch_seconds` sums the wall time of the BF generation
calls; it is not GPU-hours. Keep the GPU, batch size, software and measurement
definition fixed before comparing BF and SC latency.

The default thinking limit is 75% of B: 768/1536/3072 for B=1024/2048/4096;
the default `max_waits` is 3. The thinking limit takes precedence: if another
`Wait` plus room to continue would exceed it, BF accepts the next `</think>`
instead. The 1024/2048/4096 total budgets remain hard caps, including inserted
controls and rejected closing tokens.
One token of that limit is reserved for a forced `</think>` if needed. Thus at
least 256/512/1024 tokens remain for the answer when BF reaches the thinking
limit; an earlier accepted `</think>` leaves more. `--think-limit` and
`--max-waits` are fixed BF policy choices, not separate budgets. Answer length
can change accuracy: a short reserve may truncate the final answer, while a
large reserve forces reasoning to end sooner. Report `answer_coverage`,
`truncation_rate`, `answer_truncation_rate`, `forced_think_end_rate`, and the average thinking, answer,
and charged token counts alongside accuracy and latency.
`summary.json` also reports `total_wait_interventions` (all inserted `Wait`
events), `problems_with_wait`, and `wait_intervention_distribution` (number of
problems with 0, 1, 2, ... insertions). Each `results.jsonl` row retains its
own `wait_interventions` and `events`; a naturally generated word “Wait” is
not counted as an intervention. The local `sllm_exp.run` summary provides the
same total and distribution, naming the coverage field `rollouts_with_wait`
because that runner can produce multiple rollouts per problem.

The complete Qwen3-14B train200 results and run references are in
[`docs/TEAM_TRAIN200_BF.md`](docs/TEAM_TRAIN200_BF.md). The older
[`BUDGET_FORCING_REPORT.md`](BUDGET_FORCING_REPORT.md) describes the separate
Qwen3-0.6B MATH-500 pilot.

For BF, `--max-waits N` allows at most N rejected `</think>` attempts; an
additional attempt is accepted, so this does not guarantee that the full
thinking limit is used. New runs default to `--wait-text Wait`, matching the
literal string in the s1 paper example. The archived 100-question pilot used
`--wait-text ' Wait'`; use that flag when reproducing its setting. The chosen
string is recorded in the manifest. Generated occurrences of `Wait` remain in
the thinking event's `generated_ids`; BF insertions are separate `phase: wait`
events with `inserted_ids` and `inserted_text`, even when both decode to the
same word. Switching the string changes the experiment and requires new model
inference to measure its effect.

### Continue v2: shared states and counterfactual costs

Use a **new output directory** with this version; the manifest rejects an old
Continue run because the source hashes and result format changed. Pin the same
model revision used by other methods with `--revision` when making comparisons.
The `continue_state` object in each `results.jsonl` row contains the exact
prompt and generated prefix token IDs, prefix seed, stopping reason, and a
state hash. Other actions can read that object and start from the same token
state. The Python entry points are `collect_reasoning_state()` and
`continue_from_state()` in `sllm_exp/methods.py`; the CLI calls both. The state
contains no gold answer, but all actions must use the same model checkpoint
and tokenizer to interpret its token IDs.

If the prefix is still unfinished, `results` contains K independent Continue
rollouts from that state. Each rollout receives at most `--action-tokens`
incremental action tokens, then the common finish policy uses the remainder of
its own `--budget`. The prefix is included in each outcome's logical token
budget. K is for **offline counterfactual label collection**, so all K calls
count toward actual data-collection cost, while the prefix is physically
generated once. The 2048-token cap applies separately to each candidate
outcome; a deployed policy would pay only for the actions it actually takes.
The summary's `accuracy` is explicitly conditional on eligible rollouts and
is **not** per-problem accuracy or a best-of-K result.

If the prefix already closed thinking, `early_completion` contains one finished
answer under the same per-problem budget. If it already reached EOS, that
output is scored without another generation call. These problems are excluded
from the conditional K-way comparison and counted under `early_completion_*`
in the summary. `actual_model_generated_tokens_all_calls`,
`actual_input_tokens_processed_all_calls`, and `actual_model_seconds_all_calls`
measure the entire offline collection, counting shared prefix generation once.

After settling BF parameters on separate development questions, run the frozen
100-question slice on Qwen3-0.6B. This matches the teammate's **model size,
precision, input text, evaluator, IDs, and token-cap policy**. The 0–4 smoke
questions are part of MATH-500 and must not enter a later full-500 held-out
evaluation. The historical model revision was not pinned, so this still cannot
promise exact weight/token-level reproduction of old traces.

```bash
python -m sllm_exp.run --method bf --model Qwen/Qwen3-0.6B \
  --start-index 10 --num-problems 100 \
  --budget 2048 --think-limit 1536 --max-waits 1 \
  --output runs/bf_test100
```

For a separate Qwen3-14B 4-bit pilot, install `requirements-4bit.txt` and use
`--model Qwen/Qwen3-14B --quantization bnb4 --bnb-quant-type nf4`. Fix the
quantization type, compute dtype, double-quant setting, model revision, and
device placement identically for every 14B comparison method. The available
code does not yet implement the teammate's SC method on this 14B setup.

The included reference CSVs can be checked for question IDs, exact question
text, unique IDs, and gold strings without loading a model:

```bash
python -m sllm_exp.check_reference ../self_consistency/results/baselines/single_sc/benchmark/*7e9a009c.csv
python -m sllm_exp.check_reference ../self_consistency/results/baselines/single_sc/benchmark/*b76c079e.csv
```

`tests/test_archived_alignment.py` performs the offline v4 answer and score
comparison. This is the prerequisite for interpreting a new BF run against
the saved Single/SC numbers.

The output manifest records model ID, requested revision, resolved model
commit if available, source-file hashes, data hash, prompt, sampling and scoring setup. Results
store exact generated token IDs, the user prompt, rendered chat prompt and
prompt token IDs, raw output, final answer, intervention events,
seed, cost, latency, and correctness. For BF, the charged budget includes
generated tokens even if a closing token is discarded, inserted `Wait` tokens,
forced `</think>`, and answer tokens. Input/prefill tokens are logged
separately; they are not included in the generated-token cap. Continue's
per-rollout cost includes its shared prefix; the summary separately counts
actual model generation across all calls, sharing that prefix once. Measured
`seconds` sums generation calls and excludes model loading, parsing and Python
control overhead. BF continuation reprocesses the full prefix on each call;
that overhead enters latency and the separately logged input-token count.
`truncation_rate` means the **final generation** hit its token cap;
`forced_think_end_rate` separately reports BF's intentional thought cutoff.
Different GPU timings should be reported separately.

Stop the VM after exporting results; stopped VMs still incur disk charges.
