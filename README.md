# AI Agent 科研实验管理系统（v0.2.0）

[English Documentation (README.en.md)](README.en.md) | [架构说明](docs/architecture.md) | [快速上手](docs/quickstart.md) | [评估协议](docs/experiment_protocol.md) | [Agent 工作流](docs/agent_workflow.md)

一个**轻量、本地优先、零训练环境 MLflow 依赖**的科研实验管理模板。从 GitHub 拉下即可让任意 AI Agent 直接启用，并通过**固定文件夹契约 + 多模型注册表 + 跨虚拟环境启动器**防止长期迭代中目录失控、模型乱复制和环境冲突。

---

## 保持母版纯净

在母版根目录安装依赖后运行以下命令。请把父目录换成母版之外的位置。

```powershell
python scripts/check_clean.py --json
python scripts/init_project.py --name MVP-Test --path E:\code
Set-Location E:\code\MVP-Test
python scripts/doctor.py --json
```

纯净检查只读，返回码 0 表示通过，1 表示发现问题。它检查 Git 改动、账本、模型登记、实验目录、本机映射和常见权重、数据库文件，跳过 Python 工具缓存。它不扫描文件内容中的敏感信息。实验副本含本机映射，日常自检应使用 `doctor.py`。

初始化从 Git 工作区复制框架源码和指定模板文件，沿用母版跟踪配置，重设项目名和本机服务地址，生成空账本、看板、模型注册表和本机环境映射。目标目录必须不存在。新仓库为独立的 `main` 分支，无远程、无初始提交。检查文件后自行提交。若设置过 `EXP_MANAGER_ROOT`，请在运行实验前清除它或指向新项目。

默认选择 5001–5100 中首个可绑定端口，不启动服务或预留端口。多个项目可能在服务关闭时选到同一端口，可用 `--port 5012` 显式区分。初始化不会安装模型或创建 Conda 环境。

## 核心特性

- **固定文件夹系统**：根目录白名单由 `configs/tracking.yaml` 与 `scripts/doctor.py` 强制校验，阻止 Agent 随意新建 `test2/`、`model_new/` 等野目录。
- **多模型 & 多虚拟环境统一管理**：所有模型登记在 `configs/models.yaml` 并固定在 `models/<model_id>/`；本机环境路径隔离在 gitignored 的 `configs/env.local.yaml`；通过 `scripts/run_model.py` 一键跨环境启动对比实验。
- **纯标准库 MLflow REST v2.0 客户端**：**训练环境无需安装或升级 `mlflow`**，绝不破坏已有 PyTorch / CUDA 依赖；服务端独立运行，断线自动降级为 `pending_sync`，恢复后幂等补传。
- **单一事实源 + 非破坏性修订**：`experiments.jsonl` 仅追加运行事实，`experiments_amendments.jsonl` 仅记录人工/Agent 后验分析，MLflow 同步状态独立存放在 `tracking/sync_state.json` 并批量落盘。
- **自动化看板、谱系与安全权重管理**：自动生成 `LEADERBOARD.md` 与 `EXPERIMENT_TREE.md`（文本树 + Mermaid），权重清理默认 `dry-run` 并支持多重安全边界校验。

---

## 目录结构（固定白名单）

```text
<project-root>/
├── AGENTS.md                      # AI Agent 唯一总规范（CLAUDE.md 指向本文件）
├── pyproject.toml                 # 支持 pip install -e .
├── exp_logger.py                  # 统一记录入口（可直接运行重建看板）
├── experiments.jsonl              # 唯一追加式实验账本（禁止手改）
├── LEADERBOARD.md                 # 自动生成分组看板
├── EXPERIMENT_TREE.md             # 自动生成实验谱系（文本树 + Mermaid）
├── configs/
│   ├── tracking.yaml              # 目录白名单、模型严格模式、MLflow 与保护策略
│   ├── models.yaml                # ★ 多模型注册表（提交 Git，不含本机路径）
│   ├── env.local.yaml.example     # 本机虚拟环境路径映射模板
│   └── experiments/               # 实验与消融 YAML 配置
├── data/                          # 数据集与冻结划分（data/splits/）
├── models/                        # ★ 唯一模型代码区（每个模型一个固定目录）
├── runs/                          # 唯一运行输出区（runs/YYYY-MM-DD/<run_uid>/）
├── mlflow_storage/                # MLflow 本地 SQLite + Artifacts
├── experiment_manager/            # 核心框架包（单一纯标准库 REST v2.0 客户端）
├── scripts/
│   ├── doctor.py                  # ★ 环境、目录白名单与模型登记一键自检
│   ├── start_mlflow.py            # 跨平台 MLflow 服务启动器（另有 .ps1 薄封装）
│   ├── run_model.py               # ★ 多模型 / 多虚拟环境统一启动入口
│   ├── query_experiments.py       # Agent 实验查询 CLI（人类可读 + JSON）
│   ├── sync_mlflow.py             # 离线记录幂等补传
│   ├── clean_checkpoints.py       # 权重保护审计与 dry-run 清理预览
│   └── rebuild_dashboard.py       # 重建看板与谱系
├── examples/
│   ├── minimal_pytorch.py         # 最小 PyTorch 接入模板
│   └── demo_full.py               # 全能力隔离演示（默认临时目录，不污染仓库）
├── tests/                         # 自动化测试套件
└── docs/                          # 架构、协议、快速上手与 Agent 工作流
```

---

## 1 分钟快速启动（跨平台）

```bash
# 1. 拉取仓库并做最小安装（不改动 PyTorch/CUDA）
git clone <your-repo-url>
cd <project-root>
pip install -e .

# 2. （可选）准备独立 MLflow 服务端环境（推荐与训练环境解耦）
conda create -n mlflow-server python=3.11 -y
conda activate mlflow-server
pip install "mlflow>=2.14" PyYAML

# 3. 复制本机环境映射模板并填写各虚拟环境 python 路径（已 gitignore）
cp configs/env.local.yaml.example configs/env.local.yaml

# 4. 运行一键自检（Agent 接管仓库后的第一条命令）
python scripts/doctor.py --json
```

> Windows PowerShell 下可用 `Copy-Item configs/env.local.yaml.example configs/env.local.yaml` 替代 `cp`，启动服务既可用 `python scripts/start_mlflow.py`，也可用薄封装 `.\scripts\start_mlflow.ps1`。

---

## 启动 MLflow 与查看 UI

```bash
python scripts/start_mlflow.py
# 后台启动：
python scripts/start_mlflow.py --background
# 指定端口或存储目录：
python scripts/start_mlflow.py --port 5000 --storage-dir ./mlflow_storage
```

打开浏览器访问：<http://127.0.0.1:5000>（默认仅监听本机 `127.0.0.1`）。

---

## 接入多个模型与多个虚拟环境

1. 在 `models/<model_id>/` 下放入模型代码（每个模型固定一个目录，**不要**复制 `models/<model_id>_v2/`）；参考基线可将 `modifiable: false`。
2. 在 `configs/models.yaml` 登记模型（不含本机路径）：
   ```yaml
   models:
     baseline_a:
       code_dir: "models/baseline_a"
       entrypoint: "models/baseline_a/train.py"
       env: "env_model_a"
       role: "baseline"
       modifiable: false
       description: "Reference baseline"
     my_model:
       code_dir: "models/my_model"
       entrypoint: "models/my_model/train.py"
       env: "env_model_b"
       role: "proposed"
       modifiable: true
       description: "Proposed architecture"
   ```
3. 在本机 `configs/env.local.yaml` 映射逻辑环境名到实际 `python` 路径：
   ```yaml
   envs:
     mlflow_server: "/path/to/envs/mlflow-server/bin/python"
     env_model_a: "/path/to/envs/model_a/bin/python"
     env_model_b: "/path/to/envs/model_b/bin/python"
   ```
4. 统一通过 `run_model.py` 启动对比实验（会自动注入 `PYTHONPATH`、`EXP_MANAGER_ROOT`、`EXP_MODEL_ID`、`EXP_TRACKING_URI`，且无需在各模型环境里安装 `mlflow`）：
   ```bash
   python scripts/run_model.py --list
   python scripts/run_model.py --model my_model --config configs/experiments/example_experiment.yaml -- --lr 5e-4
   ```

当 `configs/models.yaml` 中存在已登记模型且 `workspace.model_registry_mode: "strict"` 时，未登记的“野生模型名”会被 `ExperimentTracker` 直接拦截报错。

---

## 接入训练脚本（极简 API）

完整示例见 [examples/minimal_pytorch.py](examples/minimal_pytorch.py)：

```python
from exp_logger import ExperimentTracker, compute_split_digest

split_digest = compute_split_digest(train_ids, val_ids, test_ids)

with ExperimentTracker(
    project="MyResearch",
    experiment="Model-Ablation",
    model_name="my_model",
    hypothesis="降低学习率缓解训练后期震荡",
    change="lr 1e-3 -> 5e-4",
    parent_id="exp_001",        # 首次 Baseline 设为 None
    config={"lr": 5e-4, "epochs": 20, "batch_size": 32, "seed": 42},
    protocol={
        "dataset": "MyDataset",
        "dataset_version": "v1.0",
        "split_name": "split_v1",
        "split_digest": split_digest,
        "task_type": "classification",
        "protocol_id": "protocol_v1",
        "training_budget": "epochs=20",
        "sampling_strategy": "standard",
        "primary_metric": "val_f1",
        "higher_is_better": True,
    },
    retention={"is_ablation": False, "retention_reason": ""},
) as tracker:
    for epoch in range(20):
        tracker.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1}, step=epoch)
    tracker.finish(metrics={"val_loss": val_loss, "val_f1": val_f1}, checkpoint_path=ckpt_path)
```

已完成的实验可直接调用 `log_experiment(...)` 登记；多种子结果可用 `log_multiseed_summary(...)` 计算均值与标准差。

---

## 常用运维与 Agent 查询命令

```bash
# 查询历史（支持 --json 供 AI Agent 解析）
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --recent 10
python scripts/query_experiments.py --id exp_002
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/query_experiments.py --verdict discard
python scripts/query_experiments.py --failed
python scripts/query_experiments.py --keyword attention
python scripts/query_experiments.py --lineage exp_002

# 补传离线记录（幂等，只更新 tracking/sync_state.json）
python scripts/sync_mlflow.py --dry-run
python scripts/sync_mlflow.py

# 权重安全审计（默认 dry-run，不删除真实文件）
python scripts/clean_checkpoints.py
# 确认无误后需同时指定两个开关才执行单文件删除：
python scripts/clean_checkpoints.py --execute --confirm-delete

# 重建看板与谱系 / 运行隔离演示 / 运行测试
python scripts/rebuild_dashboard.py
python examples/demo_full.py
pytest -p no:cacheprovider tests -v
```

---

## 如何让 AI Agent 接管本仓库

1. 在 Agent 会话中打开仓库根目录（`CLAUDE.md` 与 `AGENTS.md` 均可自动引导规则）。
2. 让 Agent 先跑 `python scripts/doctor.py --json` 确认目录合规、已登记模型与 MLflow 状态。
3. 提醒 Agent：所有实验只在 `models/<model_id>/` 内就地迭代，禁止新建未登记目录，完成后按 `AGENTS.md` 的三行模板汇报。

---

## 边界说明（v0.2.0）

刻意不包含自定义 Web 前端、Docker/K8s、云端存储、分布式调度、自动 HPO、LLM API 调用或向量数据库，保持系统长期稳定、精简、可读。
