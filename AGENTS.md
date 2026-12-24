# AGENTS.md — 科研实验管理与多模型治理规范

本文件约束在本工作区中操作的所有 AI Agent 与自动化流程。任何模型修改、训练、消融或分析任务均须严格遵守。

## 一、固定文件夹系统（严禁越界新建目录）

所有实验必须严格在以下顶层目录白名单内开展，**禁止在根目录新建其他业务文件夹**（如 `test2/`、`model_new/`、`outputs_final/`）：

- `configs/` — 唯一配置中心（`tracking.yaml`、`models.yaml`、`env.local.yaml`、`experiments/*.yaml`）
- `data/` — 数据集与冻结划分（`data/splits/`；原始大数据已被 `.gitignore` 忽略）
- `models/` — **唯一模型代码区**（每个模型固定一个目录 `models/<model_id>/`）
- `runs/` — 唯一实验输出区（自动生成 `runs/YYYY-MM-DD/<run_uid>/`，严禁覆盖）
- `mlflow_storage/` — MLflow 本地 SQLite 与 Artifacts 存储
- `experiment_manager/` — 实验管理框架核心（日常实验不要改动）
- `scripts/` — 统一 CLI（`doctor.py`、`start_mlflow.py`、`run_model.py`、`query_experiments.py`、`sync_mlflow.py`、`clean_checkpoints.py`、`rebuild_dashboard.py`）
- `examples/` / `tests/` / `docs/` — 最小示例、测试与文档

## 二、多模型与多虚拟环境纪律

1. **单一模型来源**：所有模型必须登记在 `configs/models.yaml`，且代码位于 `models/<model_id>/` 下。
2. **严禁复制影子目录**：调超参、改结构、做消融时，**禁止复制出 `models/<model_id>_v2/` 或其他独立目录**；必须在原 `models/<model_id>/` 内就地修改，通过 `configs/experiments/*.yaml` 参数开关与 Git commit 管理变体。
3. **保护参考基线**：`configs/models.yaml` 中标记为 `modifiable: false` 的基线模型只读，禁止修改。
4. **统一启动入口**：不同模型可能使用不同虚拟环境（路径仅映射在本机 `configs/env.local.yaml`，不提交 Git）。始终通过以下命令运行：
   ```text
   python scripts/run_model.py --model <model_id> --config configs/experiments/<cfg>.yaml
   ```
5. **严禁污染训练环境**：记录层使用纯标准库 REST v2.0 对接 MLflow，**不要**在 PyTorch/CUDA 训练环境中安装或升级 `mlflow`。

## 三、实验迭代闭环

### 实验前
1. 运行 `python scripts/doctor.py --json` 自检目录合规性、模型登记与 MLflow 状态。
2. 阅读 `LEADERBOARD.md`、`docs/experiment_protocol.md` 并查询历史与失败记录：
   ```text
   python scripts/query_experiments.py --best --json
   python scripts/query_experiments.py --verdict discard --json
   python scripts/query_experiments.py --failed --json
   ```
3. 明确 `parent_id`、单变量核心改动 `change` 和可验证假设 `hypothesis`；无新证据禁止重复失败/淘汰方向。

### 实验中
1. 必须通过 `exp_logger.py`（`ExperimentTracker` 或 `log_experiment()`）记账，禁止只在终端打印指标。
2. 默认使用验证集指标选模；严禁数据泄露、擅自改划分或依据测试集调参。
3. 严禁上传模型权重、原始敏感数据或凭据/Token 到 MLflow；MLflow 离线时不要中断训练（自动标记 `pending_sync`）。

### 实验后
1. 确认 `experiments.jsonl` 已追加、`LEADERBOARD.md` 与 `EXPERIMENT_TREE.md` 已刷新。
2. 严禁手改 `experiments.jsonl` 或 `LEADERBOARD.md`；后验补充分析统一调用 `amend_experiment()`（写入 `experiments_amendments.jsonl`）。
3. 保留全部负结果与失败证据；正式论文/消融的 `discard` 权重标记 `is_ablation=True` / `retain_checkpoint=True` 与 `retention_reason`。
4. 清理脚本默认仅 `dry-run` 预览，不得未经确认删除真实权重。

## 四、默认汇报格式（严格三行）

1. `<exp_id>`（`parent=<parent_id>`）：核心改动、主指标及数值、`Δ Baseline`。
2. 判定（`baseline` / `keep` / `discard` / `failed` / `invalid`）及一句基于证据的原因分析。
3. 基于历史实验与最新看板的下一步单变量建议。

## 五、常用命令速查

```text
python scripts/doctor.py --json
python scripts/start_mlflow.py
python scripts/run_model.py --list
python scripts/run_model.py --model <model_id> --config configs/experiments/<cfg>.yaml
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/query_experiments.py --lineage exp_002
python scripts/sync_mlflow.py
python scripts/clean_checkpoints.py
python scripts/rebuild_dashboard.py
```
