# 固定 200 题：dev300 problems 格式

已逐行解析，按参考 dev300 的字段及顺序重写；题目、gold、UID、200 题顺序保持原样。原包的 problems 格式本来就一致，因此标准化后的数据内容没有变化。

- `problems.jsonl`：8 字段，含 gold，仅评分使用。
- `problems_nogold.jsonl`：只有 uid/question，模型输入使用此文件。
- `prompts_nogold.jsonl`、`prompt.txt`：保留原包精确 prompt IDs 和模板。
- `protocol.json`、`selection.json`、`distribution.json`、`uids.txt`：保留原实验协议与题单。
- `alignment_report.json`：本次实际检查及未重新执行的项目。
- `provenance/`：原包全部文件，只作来源记录；其中构建脚本依赖原项目，不在本项目执行。

本包没有轨迹或中途 states。参考包的 657 个 states 来自真实模型生成的 token 前缀，不能由问题文本直接转换，也不能用空前缀冒充。本次未生成模型轨迹。

本次已检查所有输入清单哈希、200 题 schema/顺序/唯一性、各文件对齐、与 dev300/MATH-500 的 UID 或规范化题面重叠，以及 657 个参考 state 的哈希和前缀规则。tokenizer 重新渲染、源 solution 重新提取 gold、历史 1900/试跑 3 题排除未在本机重跑；原包审计仅保存在 provenance，不作为本次复核结论。

复跑（项目根目录；输出目录必须不存在）：

```bash
python3 scripts/align_shared_dataset.py \
  --reference /path/to/dataset_dev300_reference.zip \
  --source /path/to/shared_baseline_train200_v1.zip \
  --output data/shared_baseline_train200_v1
```
