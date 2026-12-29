# AI Agent 科研实验管理系统（v0.3.0）

[版本说明与升级注意事项](CHANGELOG.md)

[English Documentation (README.en.md)](README.en.md) | [架构说明](docs/architecture.md) | [快速上手](docs/quickstart.md) | [评估协议](docs/experiment_protocol.md) | [Agent 工作流](docs/agent_workflow.md)

一个**轻量、本地优先、零训练环境 MLflow 依赖**的科研实验管理模板。从 GitHub 拉下即可让任意 AI Agent 直接启用，并通过**固定文件夹契约 + 多模型注册表 + 跨虚拟环境启动器**防止长期迭代中目录失控、模型乱复制和环境冲突。

---

## 核心架构

研究者与 AI Agent 根据历史结果提出假设。训练代码通过统一接口记录一次，系统就能在本地判优、更新看板，并将指标同步到 MLflow。

```mermaid
flowchart TD
    A["研究者与 AI Agent"] --> P["校验评估器 · 复现基线 · 审核并冻结"]
    P -->|准入检查| B["训练与评估"]
    B -->|参数、逐轮指标、最终结果| C["统一记录接口<br/>ExperimentTracker"]
    C --> D[("本地实验记录<br/>按可比组判优并追加到账本")]
    D --> E["历史查询 · 排行榜 · 实验谱系 · 模块对照图"]
    E -->|用历史证据指导下一轮| A
    D --> F["权重保护与清理预览"]
    C -. 在线同步 .-> G["MLflow<br/>训练曲线与实验对比"]
    D -. 恢复后补传 .-> G
    style D fill:#d9f4e9,stroke:#16765b,color:#103e33,stroke-width:2px
```

**实线是本地流程，虚线是可选同步。** MLflow 离线时，训练和本地记账照常进行。服务恢复后，运行 `python scripts/sync_mlflow.py` 补传。

## 快速上手

准备 Git 和 Python 3.9+。从 Git 克隆的母版创建独立项目，在副本中配置环境并开展研究。

```powershell
git clone --branch v0.3.0 https://github.com/Trueuss/MVP_mlflow-view-process.git
Set-Location MVP_mlflow-view-process
python -m pip install -r requirements.txt
python scripts/check_clean.py --json
python examples/demo_evaluation.py
python scripts/init_project.py --name MyResearch --path ..
Set-Location ../MyResearch
python scripts/doctor.py --json
```

演示使用临时项目和合成预测。工作区自检正常时，评测协议仍可能为 uninitialized。请依次登记模型、校验评估器、复现候选基线并审核报告，再启动正式实验。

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
4. 运行 `python scripts/run_model.py --list` 检查登记结果。每个训练环境需能导入 PyYAML。

## 接入训练脚本

参见 [训练入口示例](examples/minimal_pytorch.py)。示例中的预测是合成的，真实训练使用自己的训练与验证函数。候选复现和正式运行共用一个入口。

```python
import os
from pathlib import Path
import yaml
from exp_logger import ExperimentTracker

cfg = yaml.safe_load(Path(os.environ["EXP_CONFIG_PATH"]).read_text(encoding="utf-8"))
with ExperimentTracker(
    project=cfg["project"], experiment=cfg["experiment"], protocol=cfg["protocol"],
    config=cfg["training"], resources=cfg["resources"], modules=cfg.get("modules"),
    parent_id=cfg.get("parent_id"), change=cfg["change"], hypothesis=cfg["hypothesis"],
) as tracker:
    for epoch in range(cfg["training"]["epochs"]):
        loss = train_epoch()
        y_val, pred_val = validate_model()
        tracker.log_metrics({"train_loss": loss}, step=epoch)
        tracker.log_predictions(y_val, pred_val, step=epoch)
    tracker.finish(checkpoint_path=ckpt_path)
```

主指标由统一评估器计算。已完成的实验通过 `log_experiment(..., validation_predictions=[(step, y_val, pred_val)], ...)` 重新评分。

## 正式训练前先验收评测框架

先运行 `python examples/demo_evaluation.py` 体验完整流程。演示在临时项目使用合成预测，自动清理。真实项目在登记模型后按[评测操作指南](docs/evaluation.md)执行。框架管理训练条件、统一评分、资源、统计与基线验收，沿用研究者选定的固定基准。

```powershell
python scripts/evaluation.py init --id protocol_v1
# 先按实际任务编辑 configs/protocols/protocol_v1.yaml 及实验配置
python scripts/evaluation.py validate
# 每个计划种子准备一份配置，分别运行下方候选命令
python scripts/run_model.py --candidate --model my_model --config configs/experiments/example_experiment.yaml
python scripts/evaluation.py status
# 由研究者审核报告，再填入该报告的 approval_digest
$approval = Read-Host "approval_digest"
python scripts/evaluation.py freeze --approve $approval
```

新项目默认启用准入检查。候选不计入正式账本，冻结后才登记为可信 Baseline。后续正式训练省略 `--candidate`。旧项目运行 init 即可启用。


冻结后，基于基线配置创建 `add_a.yaml`，填写对应种子的 `parent_id`、`modules: [A]`、实际资源数值、假设和改动。预览通过后再执行。

```powershell
python scripts/run_model.py --model my_model --config configs/experiments/add_a.yaml --dry-run --json
python scripts/run_model.py --model my_model --config configs/experiments/add_a.yaml
```

## 模块对照图

用 `parent_id` 记录训练起点，用 `modules` 记录本次实际启用的全部可选模块。系统自动找出同一基线轮次、同一可比组中只差一个模块的实验。即使 A+B 从 A 出发，也能同时与 B 对照。

以下为演示程序的合成验证集 F1，边上标注加入模块后的增益。

```mermaid
flowchart TD
    base["Baseline · 0.80"] -->|"+A  +0.05"| a["A · 0.85"]
    base -->|"+B  +0.03"| b["B · 0.83"]
    base -->|"+C  +0.01"| c["C · 0.81"]
    a -->|"+B  +0.03"| ab["A+B · 0.88"]
    b -->|"+A  +0.05"| ab
    a -->|"+C  +0.01"| ac["A+C · 0.86"]
    c -->|"+A  +0.05"| ac
    style ab fill:#dcfce7,stroke:#15803d,color:#14532d,stroke-width:3px
```

A+C 相对 A 提升了 0.01，但未超过当时最优的 A+B，因此仍判为 `discard`。这条对照仍可用于提出下一轮假设。

```powershell
# 在临时目录演示两轮判优，自动清理，不启动训练
python examples/demo_module_graph.py
# 在已记录模块的科研工作区，传入该轮任一实验编号
python scripts/query_experiments.py --graph exp_001 --json
```

自动生成的 `EXPERIMENT_TREE.md` 同时展示训练谱系和模块对照图。详见[接入示例与推荐规则](docs/experiment_protocol.md#4-模块对照图)。

## MLflow 与离线恢复

优先复用独立的 MLflow 环境。首次安装可运行 `conda create -n mlflow-server python=3.11 -y` 和 `conda run -n mlflow-server python -m pip install "mlflow>=2.14"`。若未自动识别，在环境映射中填写 `envs.mlflow_server` 的 Python 路径。

```powershell
python scripts/start_mlflow.py
```

打开终端输出的本机地址。母版默认 5000，独立项目通常从 5001 开始。另开终端执行 `python scripts/sync_mlflow.py --dry-run` 预览，再运行 `python scripts/sync_mlflow.py` 补传。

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
python scripts/query_experiments.py --graph exp_001 --json
python scripts/query_experiments.py --pending-sync --json

# 补传离线记录（幂等，只更新 tracking/sync_state.json）
python scripts/sync_mlflow.py --dry-run
python scripts/sync_mlflow.py

# 权重安全审计（默认 dry-run，不删除真实文件）
python scripts/clean_checkpoints.py


# 重建看板与谱系 / 运行隔离演示 / 运行测试
python scripts/rebuild_dashboard.py
python examples/demo_full.py
python -m pytest -p no:cacheprovider tests -v
```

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
│   ├── evaluation.example.yaml    # 评测协议模板
│   ├── protocols/                 # 初始化后生成，存放协议 YAML 和 state.json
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
│   ├── init_project.py            # 创建独立科研项目
│   ├── check_clean.py             # 母版纯净检查
│   ├── evaluation.py              # 评测自检、验收冻结、归档与作废
│   ├── doctor.py                  # ★ 环境、目录白名单与模型登记一键自检
│   ├── start_mlflow.py            # 跨平台 MLflow 服务启动器（另有 .ps1 薄封装）
│   ├── run_model.py               # ★ 多模型 / 多虚拟环境统一启动入口
│   ├── query_experiments.py       # Agent 实验查询 CLI（人类可读 + JSON）
│   ├── sync_mlflow.py             # 离线记录幂等补传
│   ├── clean_checkpoints.py       # 权重保护审计与 dry-run 清理预览
│   └── rebuild_dashboard.py       # 重建看板与谱系
├── examples/
│   ├── demo_evaluation.py         # 独立评测流程演示
│   ├── demo_module_graph.py       # 两轮模块对照演示
│   ├── minimal_pytorch.py         # 最小 PyTorch 接入模板
│   └── demo_full.py               # 全能力隔离演示（默认临时目录，不污染仓库）
├── tests/                         # 自动化测试套件
└── docs/                          # 架构、协议、快速上手与 Agent 工作流
```

## Agent 接续与功能边界

先读 [AGENTS.md](AGENTS.md) 和[评测指南](docs/evaluation.md)。核对工作区和协议，查询失败记录与模块图，再提出单变量改动。真实协议由研究者确认，权重清理仅预览。开发环境需安装 pytest 和 psutil，在线集成测试另需能发现 MLflow 服务端命令。

本版提供本地 CLI 和 Python 工作流。模块交互效应分析、自动论文制表及可安装的 Agent 插件仍待开发。
