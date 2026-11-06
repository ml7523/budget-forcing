# Yuetong: Budget Forcing and Continue pilots

This directory contains Yuetong Lin's Budget Forcing (BF) baseline and a
same-state Continue-only K=2 pilot for the Group 10 test-time-compute project.
No GPU experiment has been run yet. The provided dataset is the official
MATH-500 **test** JSONL (500 rows), pinned to HuggingFaceH4 commit
`6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` and SHA-256
`35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`.
Source: <https://huggingface.co/datasets/HuggingFaceH4/MATH-500>.

## Share this method with CACTest

CACTest currently uses **Git subtree**, not submodules. Keep this directory
as an independent Git repository during development. After creating a GitHub
repository for it, push the local `main` branch:

```bash
cd /path/to/project/budget_forcing
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/budget-forcing.git
git push -u origin main
```

To share a reviewed snapshot, start from the latest CACTest `main` and add
this method on a branch. Use your actual method repository URL in place of
the placeholder. A contributor with CACTest write access can push the branch
and open a pull request; otherwise use a fork or ask a teammate to import the
snapshot.

```bash
cd /path/to/project/CACTest
git pull --ff-only origin main
git switch -c add-budget-forcing
git remote add bf https://github.com/YOUR_GITHUB_USERNAME/budget-forcing.git
git fetch bf main
git subtree add --prefix=budget_forcing bf main --squash
git push -u origin add-budget-forcing
```

After the first import, use `git subtree pull --prefix=budget_forcing bf main
--squash` on a new CACTest branch to share a later version. Do not edit the
subtree copy and the development repository independently without resolving
the resulting differences.

## Important experiment boundaries

- The existing teammate report used **Qwen3-0.6B**, indices **10–109**,
  seed `42 + absolute_index`, thinking mode, temperature 0.6, top-p 0.95,
  top-k 20, and a custom `math500-v4-coordinate-spans` scorer. `prompt.txt`
  now reproduces the user message from `SC_BF_ALIGNMENT_HANDOFF.md`; the
  backend uses the same chat-template and tokenization calls. The
  [`CACTest/self_consistency`](https://github.com/muyun-yang/CACTest/tree/main/self_consistency)
  snapshot supplies the **actual** `math500-v4-coordinate-spans` extractor, voter and
  scorer. Its pinned commit and evaluator file hashes are recorded in every
  BF run. The archived v4 CSVs were checked offline: 57/100 Single, 40/100 SC,
  0 per-question extraction/vote/correctness mismatches; the Single rows also
  have 0 mismatches through BF's scoring entry point.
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

## Set up on a CUDA GPU VM

Use a GCP G2 L4 VM for Qwen3-0.6B BF16 alignment. The proposed Qwen3-14B
4-bit follow-up can also be piloted on L4 using `--quantization bnb4` and
`requirements-4bit.txt`; check VRAM with `nvidia-smi` first. A100 BF16 is a
separate 14B setup. Do not compare BF16 and 4-bit as if only the method
changed. Use a CUDA/PyTorch image, at least 100GB of disk, and verify drivers:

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
is true after installing requirements. Clone **CACTest and budget_forcing**
as sibling directories on the VM. The shared evaluator comes from
`CACTest/self_consistency/`, a normal Git subtree directory. The independent
SC development repository may be private. `--sc-repo` can point to another
checkout if needed; record the exact evaluator version and source hashes.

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
  --output runs/continue_dev5
```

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
python -m sllm_exp.check_reference ../CACTest/self_consistency/results/baselines/single_sc/benchmark/*7e9a009c.csv
python -m sllm_exp.check_reference ../CACTest/self_consistency/results/baselines/single_sc/benchmark/*b76c079e.csv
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
