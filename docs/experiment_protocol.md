# 实验评估与可比性协议 (Experiment Protocol)

新项目先完成[评测验收与冻结](evaluation.md)。训练参数、评估器、资源、种子和基线由冻结协议约束。以下原有数据字段只承担实验分组职责。使用固定基准时无需提供额外的划分摘要。新项目必须使用获批基线，并通过验证预测计算主指标。下文的手动评分示例及首条自动基线适用于尚未启用准入的旧项目。

## 1. 八维可比性约束

以下任一维度不同的实验都会被分配到独立的可比组，**严禁混合排名**：

| 维度 | 字段 | 说明 |
|---|---|---|
| 项目 | `project_id` | 隔离不同科研课题 |
| 数据集与版本 | `dataset` / `dataset_version` | 避免数据清洗/扩容前后混排 |
| 已有划分标识 | `split_name` / `split_digest` | 可沿用已有标识，不引入新的数据检查 |
| 任务类型 | `task_type` | 如 `classification`、`regression`、`ranking` |
| 评估协议 | `protocol_id` | 锁定选模、指标实现、图构建来源等口径 |
| 主指标与方向 | `primary_metric` / `higher_is_better` | 同时支持越大越好与越小越好 |
| 训练预算 | `training_budget` | 如 `epochs=50`、`steps=10000` |
| 采样与种子策略 | `sampling_strategy` / `seed_strategy` | 区分单种子 `single:42` 与多种子 `multi:1,2,3` |

## 2. 运行状态与判定规则

### 运行状态 (`status`)
- `running`：运行中
- `completed`：正常完成且主指标为有限数值
- `failed`：训练异常退出（保留堆栈日志，不参与排名）
- `interrupted`：收到中断信号退出（不参与排名）
- `invalid`：缺失主指标、主指标为 `NaN`/`Inf` 或协议违例（不参与排名）

### 判定结果 (`verdict`，仅适用于有效 `completed` 运行)
- `baseline`：新项目为获批的候选基线。旧项目为可比组首条运行或显式 `is_baseline=True` 重开的一轮基准
- `keep`：相对同组当前最优的改善幅度**严格大于** `min_delta`（默认 `0.0`）
- `discard`：持平或未超过当前最优（严格 `>` 规则）

### 权重保留与判定解耦
以下权重默认受保护，绝不进入清理候选列表：
1. Baseline 与各可比组当前最优实验；
2. 正式论文实验（`is_formal_paper=True`）与消融实验（`is_ablation=True`）；
3. 显式声明 `retain_checkpoint=True` / `protected=True` / `retention_reason` 的实验；
4. 被其他实验通过 `parent_id` 或 `depends_on_checkpoints` 引用的下游依赖，或共享权重路径；
5. 默认情况下仍处于 `pending_sync` 的实验。

## 3. 多模型对比与测试集纪律

- 所有对比模型须在 `configs/models.yaml` 中登记并固定在 `models/<model_id>/` 内，通过同一 `data/splits/` 划分和 `protocol_id` 对比。
- 默认使用**验证集**主指标选模；测试集仅在配置冻结后用于最终报告。
- 多种子结论使用 `log_multiseed_summary()` 汇总均值、标准差与有效运行数。

## 4. 模块对照图

从基线开始，在 `ExperimentTracker` 或 `log_experiment` 中传入可选模块全集。下面的片段适用于旧工作区。新项目请按[评测指南](evaluation.md)使用验证预测和协议中的参数预算。

```python
from exp_logger import log_experiment
from experiment_manager.utils import compute_split_digest

record = log_experiment(
    model_name="ToyNet", dataset="Dataset_A", protocol_id="fixed_v1",
    split_digest=compute_split_digest(train_ids, val_ids, test_ids),
    training_budget="epochs=10", seed=42, custom_group="lr=0.001",
    parent_id=parent_id, modules=active_modules,
    parameter_count=sum(p.numel() for p in model.parameters()),
    parameter_range=(10000, 10500),
    hypothesis=hypothesis, change=change,
    primary_metric="val_f1", metrics={"val_f1": val_f1},
)
```

- **节点**为一次有效实验。无可选模块时显式传 `[]`，基线也允许自带模块。省略 `modules` 的旧记录不参与推断。模块 ID 区分大小写，允许字母、数字、下划线及非首位的点和短横线。顺序无关，禁止重复。同一组合的多次运行分别保留。
- **可比性**沿用原有协议，额外按模型、参数量区间和基线轮次隔离。新项目使用冻结的资源预算，沿用固定基准，无需另填划分摘要。仅旧接口的模块图要求划分摘要，旧接口的参数量与闭区间必须同时提供或同时省略。框架依赖调用者如实上报，不能从模块名推断真实结构或控制其他超参数。改变学习率等条件时使用新的 `custom_group`。
- **边**从较小集合指向多一个模块的集合，与时间和训练依赖无关。补做对照也能补全边。原始差值 `delta` 为终点减起点，`gain_add` 在越低越好时反号，`gain_remove` 为反向增益。图边不会自动保护权重，需要复用权重时仍应登记真实依赖。
- **判优**保持原有严格 `min_delta` 规则。图中高亮本轮实测主指标最优值，平局取最早记录。历史 `keep/discard` 不会随图重建而改写。局部增益不能单独证明因果或统计显著性。
- **建议**从实测最优节点出发，每次只加减一个已观测过对照的模块。跳过本轮已尝试的组合，包括失败、中断和无效运行。按其余模块集合的对称差大小选取最近的对照，取这些边的方向性增益中位数。仅保留超过本轮基线 `min_delta` 的候选，先按距离升序、再按增益降序排列。缺少证据时返回空列表。建议不启动训练，也不保证组合可行，训练前仍应核对模块兼容性和参数预算。

运行 `python scripts/query_experiments.py --graph exp_001 --json` 可查询该轮所有实测节点、对照边、排除记录和建议依据。运行 `python scripts/rebuild_dashboard.py` 从账本重建图。使用 `python examples/demo_module_graph.py` 可在临时工作区查看两轮合成示例。
