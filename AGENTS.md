# AGENTS.md — 开发仓库与完整工作区规范（v0.5.0）

本文件约束在本工作区中操作的所有 AI Agent 与自动化流程。任何模型修改、训练、消融或分析任务均须严格遵守。

## 工作区选择

接续旧课题前，使用独立管理环境的新版 `research --workspace <目录> update --check --json` 做只读检查。通过后用 `research --workspace <目录> agent-guide` 读取引擎规范。务必保留课题自己的 AGENTS.md。兼容性检查失败时，除下述经确认的冻结恢复外停止写入，禁止自动安装、迁移或修改历史协议。详见[兼容性指南](docs/compatibility.md)。

先确认当前目录和 `EXP_MANAGER_ROOT` 指向预期项目。开发母版用 `python scripts/check_clean.py --json` 检查，保持空账本。仅在科研工作区中登记模型、创建本机环境映射、初始化协议和训练。测试与演示使用临时项目，结束后核对端口、进程与临时文件。

1. 新课题默认使用 `python scripts/init_project.py --name MyResearch --path ..` 生成精简项目。也可加 `--zip` 分发。进入生成的目录后按该目录的 [AGENTS.md 模板](docs/template/AGENTS.md) 和 [快速上手](docs/quickstart.md) 操作，在独立管理环境安装随附的 wheel，运行 `research doctor --json` 和 `research eval status`。不要在精简项目中寻找开发脚本或复制框架源码。
2. 精简项目仅保留四个业务目录。运行数据由框架按需存放在 `.research/` 和 `runs/`，看板与 `EXPERIMENT_GRAPH.md` 按需生成。迁移请保留本地状态与评测协议，不要手工切换布局或创建第二份账本。
3. 已有项目直接进入其目录。下文的脚本、旧账本路径和目录清单适用于开发仓库与 `--full` 生成的完整兼容副本。开发仓库只能用隔离测试和演示验证功能。

仅当 `research update --check --json` 明确返回 `recovery: retry_freeze` 时，暂停训练，用 `research eval status` 核对原报告和摘要。研究者确认原审批后，才可重试 `research eval freeze --approve <原摘要>`，随后重新检查兼容性和协议状态。禁止自动批准。其他错误停止写入，保留原件并核查备份。

## 一、固定文件夹系统（严禁越界新建目录）

所有实验必须严格在以下顶层目录白名单内开展，**禁止在根目录新建其他业务文件夹**（如 `test2/`、`model_new/`、`outputs_final/`）：

- `configs/` — 唯一配置中心（`tracking.yaml`、`models.yaml`、`env.local.yaml`、`protocols/`、`experiments/*.yaml`）
- `data/` — 数据集与冻结划分（`data/splits/`；原始大数据已被 `.gitignore` 忽略）
- `models/` — **唯一模型代码区**（每个模型固定一个目录 `models/<model_id>/`）
- `runs/` — 唯一实验输出区（自动生成 `runs/YYYY-MM-DD/<run_uid>/`，严禁覆盖）
- `mlflow_storage/` — MLflow 本地 SQLite 与 Artifacts 存储
- `experiment_manager/` — 实验管理框架核心（日常实验不要改动）
- `scripts/` — 统一 CLI（含 `check_clean.py`、`init_project.py`、`doctor.py`、`evaluation.py` 与下方运行和查询工具）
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

### 先验收评测框架
1. 阅读 [评测指南](docs/evaluation.md)，运行 `python scripts/doctor.py --json` 和 `python scripts/evaluation.py status`。目录自检通过不代表协议已冻结。未冻结时仅做准备、诊断和候选复现。
2. 新协议用 `python scripts/evaluation.py init --id protocol_v1` 建立。沿用既定基准，明确训练条件、验证指标、资源区间、种子、判优阈值和基线参考值。执行 `python scripts/evaluation.py validate` 校验评估器。
3. 用 `run_model.py --candidate` 逐个复现计划种子，核对 status 报告。候选暂不排名。必须由研究者审核完整报告和对应的 `approval_digest` 后才能冻结，禁止自动批准真实项目或放宽容差迎合结果。
4. 冻结后核对已登记的各种子基线。不得手改冻结快照或绕过准入。变更口径时记录原因，归档旧协议并建立新版本。发现评测错误需先报告影响范围，作废会使该协议下已完成的记录退出本地排名。

### 每轮实验前
1. 再次核对当前协议、模型、环境与资源预算，用 `run_model.py --dry-run --json` 配合模型和配置预检，禁止额外命令行参数覆盖正式配置。
2. 阅读 `LEADERBOARD.md`、`docs/experiment_protocol.md` 并查询历史与失败记录：
   ```text
   python scripts/query_experiments.py --best --json
   python scripts/query_experiments.py --verdict discard --json
   python scripts/query_experiments.py --failed --json
   ```
3. 明确 `parent_id`、单变量核心改动 `change` 和可验证假设 `hypothesis`；无新证据禁止重复失败/淘汰方向。
4. 消融模式先查询 `--graph <exp_id> --json`，在配置中写出本次全部启用的可选模块，空集用 `modules: []`。每轮只增减一个模块，其他训练条件保持不变。跨模型对比模式省略实验配置中的 `modules`。

### 实验中
1. 必须通过 `exp_logger.py`（`ExperimentTracker` 或 `log_experiment()`）记账，禁止只在终端打印指标。
2. 用 `tracker.log_predictions(y_val, pred_val, step=epoch)` 计算验证集主指标，辅助指标用 `log_metrics`。禁止手填主指标或最佳轮次。严禁数据泄露、擅自改划分或依据测试集调参。
3. 严禁上传模型权重、原始敏感数据或凭据/Token 到 MLflow；MLflow 离线时不要中断训练（自动标记 `pending_sync`）。

### 实验后
1. 确认 `experiments.jsonl` 已追加、`LEADERBOARD.md` 与 `EXPERIMENT_TREE.md` 已刷新。
2. 严禁手改 `experiments.jsonl` 或 `LEADERBOARD.md`；后验补充分析统一调用 `amend_experiment()`（写入 `experiments_amendments.jsonl`）。
3. 保留全部负结果与失败证据；正式论文/消融的 `discard` 权重标记 `is_ablation=True` / `retain_checkpoint=True` 与 `retention_reason`。
4. 清理脚本默认仅 `dry-run` 预览，不得未经确认删除真实权重。
5. 消融后复核模块对照图。`parent_id` 表示训练来源，图边表示同组、同轮只差一个模块的对照。局部增益与超过同组最优的判定分开报告。推荐仅用于提出假设，不得声称已证明因果或模块交互效应。

## 四、正式实验或批次结束后的汇报格式（严格三行）

1. `<exp_id>`（`parent=<parent_id>`）：核心改动、主指标及数值、`Δ Baseline`。
2. 判定或运行状态（`baseline` / `keep` / `discard` / `failed` / `interrupted` / `invalid`）及一句基于证据的原因分析。
3. 基于历史实验与最新看板的下一步单变量建议。

## 五、常用命令速查

```text
python scripts/doctor.py --json
python scripts/evaluation.py status
python scripts/start_mlflow.py
python scripts/run_model.py --list
python scripts/run_model.py --candidate --model <model_id> --config configs/experiments/<baseline>.yaml
python scripts/run_model.py --model <model_id> --config configs/experiments/<cfg>.yaml
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/query_experiments.py --lineage exp_002
python scripts/query_experiments.py --graph exp_002 --json
python scripts/sync_mlflow.py
python scripts/clean_checkpoints.py
python scripts/rebuild_dashboard.py
```
