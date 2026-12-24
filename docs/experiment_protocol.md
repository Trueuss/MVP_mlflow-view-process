# 实验评估与可比性协议 (Experiment Protocol)

## 1. 八维可比性约束

以下任一维度不同的实验都会被分配到独立的可比组，**严禁混合排名**：

| 维度 | 字段 | 说明 |
|---|---|---|
| 项目 | `project_id` | 隔离不同科研课题 |
| 数据集与版本 | `dataset` / `dataset_version` | 避免数据清洗/扩容前后混排 |
| 数据划分与摘要 | `split_name` / `split_digest` | 须通过 `compute_split_digest()` 覆盖全部 train/val/test 索引 |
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
- `baseline`：可比组首条运行或显式 `is_baseline=True` 重开的一轮基准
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
