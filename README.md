# Budget Forcing and Continue pilots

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
provenance, generation settings, and `gold_answer` are supported. A minimal
state looks like:

```json
{"state_id":"s001","problem_id":"math_123","prompt_ids":[1,2],"prefix_ids":[3,4],"total_budget":2048,"spent_tokens":512,"remaining_tokens":1536}
```

The two short ID lists above are only a schema illustration; real IDs must
come from the same checkpoint, tokenizer, chat template, and thinking mode.
`spent_tokens` includes all earlier generated, discarded, and inserted tokens,
so it may exceed `len(prefix_ids)`. The action never regenerates that prefix.

```python
from sllm_exp.controller_actions import run_action

# One Continue step in the shared outcome format; Chen's wrapper may continue.
step = run_action(backend, state, action="continue",
                  protocol={"action_budget": 512, "finish": False}, seed=43)

# One BF step, then the common natural finisher to a terminal outcome.
finished = run_action(backend, state, action="budget_forcing",
                      protocol={"action_budget": 512, "max_waits": 1,
                                "finish": True}, seed=43)
```

`continue_action()` and `budget_forcing_action()` are also available for
single-step calls. Each outcome has `status`, `done`, `final_answer`,
`finish_reason`, `delta_generated_tokens`, `delta_inserted_tokens`,
`delta_charged_tokens`, `total_charged_tokens`, `traces`, and `events`.
The BF trace records rejected `</think>` in generated cost even though it is
absent from the retained `prefix_ids`. For a next controller step, use the last
trace's `prefix_ids` and the outcome's `total_charged_tokens`; never charge
only the retained prefix. No action sees the gold answer. An unfinished
`done=false` step is **not** a wrong full-problem answer.

Shared states carry `total_budget`, `spent_tokens`, and optionally
`remaining_tokens`; the runner checks that the latter equals their difference.
Each outcome reports `spent_tokens_before_action`,
`remaining_tokens_before_action`, `allocated_action_budget`,
`remaining_tokens_after_action`, and `remaining_tokens_after_rollout`. The
action allocation is `min(requested action_budget, total_budget - spent_tokens)`.
The common finisher, when enabled, can use only the post-action remainder. All
generated, rejected, and inserted control tokens count toward the global cap;
prompt tokens do not. For example, budget 2048 and historical cost 512 leave
1536 tokens, so a requested 512-token action receives at most 512, with at most
1024 left for later actions or the finisher.

`action_budget` is the additional allowance **from the saved state**, capped
by the global remaining budget. It is not the old pilot's absolute 1536-token
thinking limit. `finish=True` uses one common natural continuation with the
remaining allowance; BF can force `</think>` inside its action step. The
controller may instead use `finish=False` and choose another action. These
new shared-state outcomes are separate from the archived 0.6B BF/Single pilot.

When the shared state JSONL arrives, run a one-state smoke test first:

The **Single trajectory builder** uses 0.6/0.95/20 to create prefixes. This
runner uses **action** sampling 0.7/0.9/20 by default, matching the SC Branch
runner. Keep the model name, revision, tokenizer, and action sampling identical
across action comparisons; the state provenance check rejects a different model.

```bash
python -m sllm_exp.run_shared_states \
  --states shared/chen_states.jsonl --output results/shared_state_smoke/continue.jsonl \
  --model-name Qwen/Qwen3-14B --action continue --action-budget 512 \
  --rollout-seeds 43 44 --max-states 1 --step-only

python -m sllm_exp.run_shared_states \
  --states shared/chen_states.jsonl --output results/shared_state_smoke/bf.jsonl \
  --model-name Qwen/Qwen3-14B --action budget_forcing --action-budget 512 \
  --max-waits 1 --rollout-seeds 43 44 --max-states 1 \
  --evaluate --labels shared/labels.jsonl
```

The second command runs the common finisher. With `--labels`, it reads gold
answers from a separate file and never passes them to the action. For legacy
input, `--evaluate` without `--labels` still expects `gold_answer` in each
state row. Omit `--evaluate` when labels are not available. SC Branch accepts
the same `states.jsonl` for action execution; its current runner requires
inline gold for its optional `--evaluate`, so grade Branch outcomes offline
when using separate labels. The runner records the source state SHA-256, scorer/code hashes,
model identity, and each seed's actual new-token cost. It will not overwrite
existing outputs. Qwen3-14B BF16 needs hardware that fits it; using 4-bit on
the L4 changes model identity and must be coordinated with the team states.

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
  --budget 2048 --think-limit 1536 --max-waits 1 \
  --output runs/bf_dev5

python -m sllm_exp.run --method continue --model Qwen/Qwen3-0.6B \
  --start-index 0 --num-problems 5 \
  --budget 2048 --prefix-tokens 512 --action-tokens 512 --k 2 \
  --output runs/continue_v2_dev5
```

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
