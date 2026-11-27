# Continue / BF：给 Chen 的代码交付

入口：`sllm_exp.controller_actions.continue_action` 和
`sllm_exp.controller_actions.budget_forcing_action`。
按 Inki 最新说明，完整入口执行 **动作 → 共同策略 → 最终答案 outcome**。
共同策略使用同一个基模和公共 prompt；**公共 prompt 由 Inki 后续提供**，
本仓库提供可注入接口，不内置一套替代 prompt。

## 调用方式

```python
from sllm_exp.controller_actions import continue_action, budget_forcing_action

# state：保存的精确 token 状态；backend：已经加载的模型。
# common_policy：Inki 实现并传入的函数，协议见下文。
settings = dict(action_budget=512, seed=43,
                temperature=0.6, top_p=0.95, top_k=20,
                common_policy=common_policy)

continued = continue_action(state, backend, **settings)
forced = budget_forcing_action(state, backend, max_waits=1, **settings)
answer = continued["final_answer"]
```

这两个调用是从同一个原始 state 出发的独立对比，不是顺序执行。
默认 `finish=True`，完整入口负责调用共同策略并返回最终结果。
共同策略尚未接入时明确报错，且不会先生成动作 tokens。
仅调试动作阶段时用 `finish=False`，此时不要求共同策略。
`run_action(state, backend, action="continue", ...)` 也支持相同参数；
旧 backend-first 参数顺序和 `protocol` 映射仍兼容。

可以直接传 Muyun 的 `TransformersBackend`。动作通过
`HFBackend.from_backend(backend)` 复用其 `.model`、`.tokenizer` 和身份信息，
共同策略拿到的是传入的原始 backend 对象，不会再加载一份模型。
也支持本仓库的 `HFBackend`；适配器面向 Transformers，不自动支持其他推理引擎。

## 动作与预算

必需字段：`state_id`、`problem_id`、`prompt_ids`、`prefix_ids`、
`total_budget`、`spent_tokens`。保留并核验已有模型身份信息，不修改输入 state。
默认 seed 为 43，动作采样为 temperature=0.7、top_p=0.9、top_k=20；
显式参数覆盖兼容的 `protocol` 映射，不自动继承前缀采集时的采样设置。

- Continue 自然续写：`action_budget` 是上限，不抑制 `</think>` / EOS，
  不强制写满、不强制关闭 thinking。可在动作内自然进入答案阶段。
- BF 保留自身的 Wait、拒绝关闭和必要关闭控制；动作后同样交给公共回调。
- 两者分配 `min(action_budget, total_budget - spent_tokens)`，不提前扣收尾预留。
- 原题 prompt 不扣生成预算；新增生成、丢弃、插入的控制或公共 prompt tokens 均计费。
  历史费用只加一次，不能用保留前缀长度代替累计用量。

例如总额 4096、历史已用 1024、动作实际花 512：共同策略收到已用 1536、
剩余 2560。若动作提前 EOS，不重复续写；若动作耗尽全局预算，也不调用共同策略。
预算耗尽且无法提取答案时返回 `final_answer=None`。

## Inki 需要实现的共同策略接口

类型声明和计费检查在 `sllm_exp/common_policy.py`。

```python
def common_policy(state, backend, *, remaining_budget, seed,
                  temperature, top_p, top_k):
    # state 是动作结束后的私有副本，包含完整 prompt_ids / prefix_ids，
    # 更新后的 spent_tokens / remaining_tokens，以及模型身份字段。
    # 使用同一个 backend、公共 prompt，在 remaining_budget 内继续并作答。
    # inserted 包括公共 prompt / 控制 token，generated 包括丢弃的生成。
    # 以下名称是实现方计算得到的值，不是内置公共策略。
    return {
        "done": True,
        "final_answer": answer,  # 提取后的 str，无法作答则 None
        "finish_reason": reason,  # 例如 eos 或 budget_exhausted
        "delta_generated_tokens": generated,
        "delta_inserted_tokens": inserted,
        "delta_charged_tokens": generated + inserted,
        "total_charged_tokens": state["spent_tokens"] + generated + inserted,
        "latency_sec": elapsed_seconds,
    }
```

回调负责公共 prompt 的实际构造、生成停止和答案提取；这里不替 Inki 决定 prompt。
传入的 seed 和采样参数与动作调用相同；若公共策略使用其他阶段规则，
由该策略显式实现，并建议用可选的 `policy_metadata` 记录 prompt 版本和实际设置。

必须返回 terminal outcome，三项 delta 只计算共同策略新增费用。
`total_charged_tokens` 必须等于接收状态的已用量加本阶段费用；不能超过总预算。
若报告 `budget_exhausted`，必须确实用尽余额。费用、终态和可选 traces 会被检查。
回调输入不含 gold，返回值也不能含 gold / 正确率；评分在动作外单独进行。

不要求交付思考文本。可选 `traces` 若提供，每条包含三项 delta 成本，合计必须与
回调费用一致；若还提供 `generated_ids` / `inserted_ids`，长度须与相应费用一致。
不提供 traces 时，接口自动保留一条费用摘要，不编造 token IDs 或推理过程。

## 返回结果与 CLI

最终 outcome 保留 `state_id`、`action`、`status`、`done`、`final_answer`、
`finish_reason`、三项 `delta_*`、`total_charged_tokens` 和 `traces`。
完整模式的费用覆盖动作和共同策略；`intermediate` 留存动作边界，
`remaining_tokens_after_action` 是交接余额，`remaining_tokens_after_rollout` 是最终余额。
`next_state=None` 表示完整流程已结束。Continue 的新格式为 `chen-outcome-v2`。

公共函数接入后可运行（`your_team.common_policy:finish` 是待替换的模块示例）：

```bash
python -m sllm_exp.run_shared_states \
  --states shared/states.jsonl --output runs/continue/outcomes.jsonl \
  --action continue --action-budget 512 --rollout-seeds 43 44 \
  --common-policy your_team.common_policy:finish
```

CLI 默认完整模式；`--step-only` 只调试动作。旧 `--finish-reserve` 接收后警告并忽略。
用 `--labels ... --evaluate` 单独评分；outcomes、manifest、summary 和可选 grades
写入新路径。manifest 记录回调名称、协议和本仓库代码哈希，回调可记录自己的版本元数据。

## 验证范围

CPU 测试使用模拟模型，覆盖自然 EOS、thinking 结束后继续、精确状态交接、
累计预算、公共 prompt 费用、非法回调结果、CLI 和共享模型适配；
还检查真实 Branch 函数与 Continue 可以共享同一个模拟模型。
没有运行真实 Qwen3-14B GPU 验证。

普通 BF/Single 基线与独立的 `team_actions` 协议保留原行为。
旧版本的“Continue 强制写满 + 可选强制收尾”不再是本交付入口的定义。
