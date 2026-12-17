"""CPU-only: freeze a shared 200-question MATH train baseline input bundle."""
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.dev300_collection import audit_reference, render, write_rows, atomic, sha, MODEL, REVISION, DATA_REVISION
from scripts.state_collection import bowen_data as data

REFERENCE = ROOT / 'counterfactual_pilot_bundle/dataset_dev300_reference/dataset_dev300_reference'
HISTORY = ROOT / 'results/handoffs/chen_team_1900_trajectories_v1/problem_index_1900.jsonl'
PILOT = ROOT / 'results/modal_dev300_states/dev300_vllm_db308c348a0bf6ab/problems.jsonl'
MATH500 = ROOT / 'counterfactual_pilot_bundle/shared_baseline_states_v1/dataset.jsonl'
PROMPT = ROOT / 'exports/final_paper_sources_20261210/adaptive_restart/prompt.txt'
OUT = ROOT / 'counterfactual_pilot_bundle/shared_baseline_train200_v1'
SEED = 20261212


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main():
    from datasets import load_dataset
    from transformers import AutoTokenizer
    if OUT.exists():
        raise FileExistsError(f'Frozen bundle already exists; refusing overwrite: {OUT}')
    train = {s: list(load_dataset(data.DEV_NAME, s, split='train', revision=DATA_REVISION))
             for s in data.DEV_SUBJECTS}
    if sum(map(len, train.values())) != 7500:
        raise ValueError('Pinned source must contain 7500 train questions')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    template = PROMPT.read_text()
    # The extractor is imported lazily by audit_reference, matching the remote collector.
    sys.path.insert(0, str(ROOT / 'scripts/state_collection'))
    reference_audit = audit_reference(REFERENCE, tokenizer, template, train)
    reference = rows(REFERENCE / 'problems.jsonl')
    history = rows(HISTORY)
    pilot = rows(PILOT)
    reference_ids = {p['uid'] for p in reference}
    history_ids = {p['problem_id'] for p in history}
    pilot_ids = {p['uid'] for p in pilot}
    excluded_ids = reference_ids | history_ids | pilot_ids
    normalize = data.normalize_question
    history_texts = set()
    for uid in excluded_ids:
        _, subject, index = uid.split(':')
        history_texts.add(normalize(train[subject][int(index)]['problem']))
    math500 = data.read_math500_jsonl(MATH500)
    math500_texts = {normalize(p['problem']) for p in math500}
    pool = []
    for subject in sorted(train):
        for index, row in enumerate(train[subject]):
            uid = f'math_train:{subject}:{index}'
            if uid in excluded_ids or normalize(row['problem']) in history_texts | math500_texts:
                continue
            answer = data.last_boxed(row['solution'])
            if answer is not None:
                pool.append(dict(uid=uid, question=row['problem'], gold=data.clean_dev_gold(answer),
                    source='math_train', index=index, source_id=None, level=row.get('level'), subject=subject))
    # Uniform shuffle of eligible rows. Reject text duplicates rather than count the same input twice.
    random.Random(SEED).shuffle(pool)
    selected, seen = [], set()
    for p in pool:
        key = normalize(p['question'])
        if key not in seen:
            selected.append(p)
            seen.add(key)
        if len(selected) == 200:
            break
    if len(selected) != 200:
        raise ValueError('Not enough eligible unique questions')
    ids = {p['uid'] for p in selected}
    text = {normalize(p['question']) for p in selected}
    assert not ids & excluded_ids and not text & (history_texts | math500_texts)
    OUT.mkdir()
    write_rows(OUT / 'problems.jsonl', selected)
    write_rows(OUT / 'problems_nogold.jsonl', [{'uid':p['uid'],'question':p['question']} for p in selected])
    # Useful for checking tokenizer/prompt alignment, without exposing gold or a generated prefix.
    write_rows(OUT / 'prompts_nogold.jsonl', [dict(uid=p['uid'], question=p['question'],
        prompt_ids=render(tokenizer, template, p['question'])) for p in selected])
    (OUT / 'prompt.txt').write_bytes(PROMPT.read_bytes())
    (OUT / 'uids.txt').write_text(''.join(p['uid']+'\n' for p in selected))
    atomic(OUT / 'reference_audit.json', reference_audit)
    plan = dict(dataset=data.DEV_NAME, dataset_revision=DATA_REVISION, split='train',
        num_problems=200, selection_seed=SEED, eligible_rows=len(pool),
        selection_rule='shuffle eligible source rows with random.Random(seed), keep first 200 unique normalized texts',
        excluded_reference_uids=len(reference_ids), excluded_historical_uids=len(history_ids),
        excluded_pilot_uids=len(pilot_ids), excluded_union_uids=len(excluded_ids),
        additional_text_exclusion='whitespace-normalized historical/pilot and all 500 MATH-500 questions',
        selected_uids=[p['uid'] for p in selected],
        exclusions_sha256={'reference_problems':sha(REFERENCE/'problems.jsonl'),
                           'history_1900':sha(HISTORY),'pilot_3':sha(PILOT),'math500':sha(MATH500)},
        reference_audit=reference_audit)
    atomic(OUT / 'selection.json', plan)
    audit = dict(complete=True, kind='dataset preparation only; no model inference', problems=200,
        unique_uids=len(ids), unique_normalized_questions=len(text),
        overlap_reference300_uids=len(ids & reference_ids), overlap_history1900_uids=len(ids & history_ids),
        overlap_pilot3_uids=len(ids & pilot_ids), overlap_historical_or_pilot_text=len(text & history_texts),
        overlap_math500_text=len(text & math500_texts), gold_reextracted_from_pinned_train=200,
        prompt_rendered_with_pinned_tokenizer=200, reference_audit=reference_audit)
    atomic(OUT / 'dataset_audit.json', audit)
    atomic(OUT / 'protocol.json', dict(format_version='shared-original-problem-baseline-v1',
        model=MODEL, model_revision=REVISION, dtype='bfloat16', quantization='none', enable_thinking=True,
        temperature=0.6, top_p=0.95, top_k=20, input='original question; empty reasoning prefix; historical cost=0',
        budgets=[1024,2048,4096], sc_num_samples=2,
        sc_budget_rule='each sample cap = total budget / N; no redistribution of unused tokens',
        seed=42, problem_seed_rule='(42 + position in problems.jsonl) % 2**32',
        prompt_sha256=sha(PROMPT), gold_rule='last_boxed + clean_dev_gold from the reference implementation',
        evaluator='shared project math500-v5-wrapped-labels; mathematical-equivalence voting',
        hardware_and_environment='must match across methods for latency comparison; freeze after GPU pilot',
        holdout_rule='exclude these 200 UIDs/texts from Adaptive/controller fitting and tuning; confirm with owners'))
    from collections import Counter
    atomic(OUT / 'distribution.json', {'subjects':dict(Counter(p['subject'] for p in selected)),
                                      'levels':dict(Counter(p['level'] for p in selected))})
    (OUT / 'README.md').write_text('''# SC / BF / Adaptive 共同 baseline：固定 200 题

本包是最终共享题单，不包含生成结果或中途 states。三种方法都从原题开始。
来源：EleutherAI/hendrycks_math 固定版本 train；不是 MATH-500 测试结果。
200 题与参考 300、历史 1900、3 道试跑题均无 UID 或空白规范化题面重复；也与全部 MATH-500 题面无此类重复。
这不表示做过语义去重或预训练污染检测。

## 文件

- problems_nogold.jsonl：200 行，只有 uid/question，给方法运行。
- problems.jsonl：同样顺序的 200 行，含 gold；仅评分使用，不拼入模型 prompt。
- prompt.txt、prompts_nogold.jsonl：共同提示词及固定 14B tokenizer 渲染后的精确 prompt IDs。
- uids.txt：固定顺序题目 ID。
- selection.json、dataset_audit.json、reference_audit.json：选题规则、排除和检查记录。
- protocol.json：原题起点、14B BF16、采样参数、预算、种子及评分口径。
- distribution.json：科目和难度分布；选择不根据模型答题结果筛选。
- SHA256SUMS.json：交付文件哈希。

## 三人共同约定

使用全部 200 行及原始顺序，不各自重抽；输出保留 uid。不要把同一题在不同预算下重复计算成新题。
三种方法统一模型 commit、prompt、初始空 prefix、评分器和每题总预算。
比较 latency 时，还需相同 GPU 型号/数量、引擎版本、batch 配置和测量定义，并记录实际环境。
SC 默认 N=2；预算 1024/2048/4096 对应每样本上限 512/1024/2048。BF/Adaptive 的干预额外开销也计入各自总预算。
Adaptive/controller 训练与调参不得使用本题单；需负责同学确认其训练题/调参题确实不重叠，才能作为共同留出比较。

## 在当前项目跑 SC

先预览配置，不启动远端计算：
```bash
python -m modal run scripts/modal_sc_team.py --dataset-dir counterfactual_pilot_bundle/shared_baseline_train200_v1 --total-budget 4096 --num-samples 2 --plan-only
```
实际运行时去掉 --plan-only；请先确认试跑、账户额度和团队的环境对齐。
本包整理过程只做 CPU 数据处理，没有启动 GPU，也没有运行这 200 题的 baseline。
''')
    (OUT / 'SEND_TO_TEAM.txt').write_text('''这份是我们三种 baseline 共用的固定 200 道新题。来自固定版本 MATH train，与参考 300、历史 1900 及 3 道试跑题均不重复。
请 SC、BF、Adaptive 都使用 problems_nogold.jsonl 的全部 200 行、同一顺序，从原题开始，不使用中途 states。
problems.jsonl 含 gold，仅离线评分使用；prompt.txt 和 prompts_nogold.jsonl 用于核对输入。
模型统一 Qwen3-14B BF16 固定 commit、thinking on，预算 1024/2048/4096，具体参数见 protocol.json。
请确认 Adaptive/controller 不用这 200 题训练或调参。正式比较 latency 前，GPU/引擎/软件/batch 和测量口径也需一致。
请勿各自重抽题，输出按 uid 对齐。数据源是 MATH train，此轮结果与之前 MATH-500 结果分别报告。
''')
    (OUT / 'gold_extraction_reference.py').write_bytes((ROOT/'scripts/state_collection/bowen_data.py').read_bytes())
    (OUT / 'build_dataset_in_project.py').write_bytes(Path(__file__).read_bytes())
    atomic(OUT / 'SHA256SUMS.json', {p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    archive = OUT.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            z.write(p, OUT.name+'/'+p.name)
    print(json.dumps(audit, indent=2))
    print(f'BUNDLE: {OUT}\nZIP: {archive}\nZIP SHA256: {sha(archive)}')


if __name__ == '__main__':
    main()
