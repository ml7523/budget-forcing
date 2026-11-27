# Continue / BF：给 Chen 的代码交付

对齐 Muyun 的 `self-consistency` 提交 `7a6df10` 中的
`src.methods.controller_branch.branch_action`。本交付入口是
`sllm_exp.controller_actions`，不是独立的 `team_actions` 自然 Continue 协议。

## 一次加载，分别调用动作

两个仓库都需要在 Python import 路径中；共享 scorer 使用同一份 SC checkout。

```python
from src.backends.transformers_backend import TransformersBackend
from src.methods.controller_branch import branch_action
from sllm_exp.controller_actions import continue_action, budget_forcing_action

backend = TransformersBackend(
    model_name="Qwen/Qwen3-14B",
    enable_thinking=True,
    revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
)

settings = dict(action_budget=512, seed=43,
                temperature=0.6, top_p=0.95, top_k=20)

# 同一个原始 state、同一份已加载模型；三次调用是独立反事实动作。
continued = continue_action(state, backend, **settings)
branched = branch_action(state, backend, num_branches=2, **settings)
forced = budget_forcing_action(state, backend, max_waits=1, **settings)
```

BF/Continue 自动建立一个轻量 `HFBackend.from_backend(backend)` 适配对象，
引用原来的 model 和 tokenizer，不加载第二份权重，也不修改 Branch 后端。
模型 revision、tokenizer 指纹和 generation signature 仍检查；不能移除身份字段绕过不匹配。
原生 HFBackend 也仍可使用。其他推理引擎需要另写适配器。

## 输入、预算与输出

- 必需 state 字段：`state_id`、`problem_id`、`prompt_ids`、`prefix_ids`、
  `total_budget`、`spent_tokens`。直接延续精确 IDs，不修改输入 state，不读取 gold。
- 两个动作均分配 `min(action_budget, total_budget-spent_tokens)`，不先扣收尾预留。
- Continue 保留延长 thinking 的定义：抑制 `</think>` 和 EOS，填满动作额度。
  BF 保留拒绝关闭、插入 Wait 和必要关闭 token 的控制逻辑。
- 默认 `seed=43`；有效默认采样为 `0.7/0.9/20`，与 Branch 函数相同。
  上例显式使用 `0.6/0.95/20`。显式采样优先于兼容的 `protocol` 映射；
  不会自动继承 state 中用于采集前缀的采样设置。
- outcome 保留 Branch 的核心：`state_id/action/status/done/final_answer/finish_reason`、
  三项 `delta_*`、`total_charged_tokens` 和 `traces`；另有 requested/allocated action budget。
- 每条 trace 有完整 `prefix_ids`、`generated_ids`、`inserted_ids`、`raw_response`、
  `candidate_answer`、`has_thinking_end`、`has_eos`、`finish_reason` 和三项 delta 成本。
- 所有生成、丢弃、插入的 tokens 均计费；历史成本只加一次。
  下一阶段 `spent_tokens` 必须来自 `total_charged_tokens`，不能以保留前缀长度代替。
- `intermediate` 保存动作边界的完整状态；合法续写时 `next_state` 可直接复用。
  EOS 路径或已终止时 `next_state=None`，仍能通过 trace 查看准确的完整前缀。

## 收尾开关

默认 `finish=False`，只做动作，与 Branch 的动作阶段边界一致。
动作有答案或耗尽全局预算时 `done=True`；其他正常动作结束返回 `done=False`。
动作阶段 EOS 而无答案、仍有预算时，由 Chen 的 wrapper 决定 Restart/Stop；
不得继续解码带 EOS 的前缀。非法 BF 协议（例如缺失 thinking 起始）也可能终止并报告原因。

可选 `finish=True`：Continue 在剩余预算内插入 `</think>\n\n` 并生成答案，
BF 在剩余预算内自然续写。所有收尾 token 加入 delta 总成本，
`remaining_tokens_after_action` 保留动作边界余额，`remaining_tokens_after_rollout` 为最终余额。
动作耗尽预算时不运行收尾。Continue 若余额不足以插入关闭文本并生成至少一 token，
不插入控制 token，返回 `finish_status="insufficient_budget"`，保持可用动作状态。
收尾是可选的单路径策略；跨 Branch 的统一收尾与聚合仍由 Chen 的 wrapper 决定。

同一 controller 决策只选择一个动作，随后统一流程完成作答；
这里的可复用状态也可供 wrapper 消费，不要求实现多轮 controller。
K 次 rollout 由调用方用明确 seeds 从同一原始 state 调度。

## CLI 与兼容入口

`python -m sllm_exp.run_shared_states` 默认单步；加 `--finish` 才收尾。
`--step-only` 保留为显式单步选项。旧 `--finish-reserve` 参数接收后警告并忽略，
不会缩减 controller 动作预算；`team_actions` 的独立协议保持自己的 reserve 规则。
支持固定 `--revision`、独立 `--labels --evaluate`，gold 不进入动作。
`done=False` 不计作完整解题正确率。

通用分发支持 `run_action(state, backend, action="continue", action_budget=512, ...)`。
旧 backend-first 顺序和 `protocol` 映射仍可调用，但默认也不收尾；
旧调用若需要自动收尾，必须显式传 `finish=True`。

## 验证范围

相关 CPU 检查（模拟模型，不下载权重、不申请 GPU）：

```bash
python -m unittest discover -s tests -p 'test_controller_actions.py' -v
python -m unittest discover -s tests -p 'test_shared_backend.py' -v
```

测试覆盖默认单步、完整动作预算、精确 trace 和成本、收尾余额边界、
backend 身份不匹配，以及真实 Branch 函数与 Continue 共用模拟模型对象。
这不是 Qwen3-14B 的真实 GPU smoke 或准确率结果。原始 BF/Single 结果不受本次修改影响。
