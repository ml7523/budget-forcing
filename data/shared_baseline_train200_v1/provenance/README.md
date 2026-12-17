# SC / BF / Adaptive 共同 baseline：固定 200 题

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
