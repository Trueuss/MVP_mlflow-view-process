# AI Agent 科研实验管理系统（v0.5.0）

[版本说明](CHANGELOG.md) | [已有项目兼容性检查](docs/compatibility.md)

[English Documentation (README.en.md)](README.en.md) | [架构说明](docs/architecture.md) | [快速上手](docs/quickstart.md) | [评估协议](docs/experiment_protocol.md) | [Agent 工作流](docs/agent_workflow.md)

## 让 Agent 创建科研项目

在准备存放课题的目录中打开能运行终端命令的 Agent，复制下面整段提示词即可。无需手动下载或解压模板。

```text
请在当前目录下创建名为 MyResearch 的精简科研项目。如果同名路径已存在，请停止并告诉我，不要覆盖。

1. 记下当前目录的绝对路径。将 https://github.com/Trueuss/MVP_mlflow-view-process.git 的 v0.5.0 标签克隆到临时目录。
2. 在临时仓库中按 README 准备独立构建环境，使用 scripts/init_project.py 生成精简项目。--name 传 MyResearch，--path 传第一步记下的绝对路径。不要使用 --full 或 --zip。
3. 进入生成的 MyResearch，阅读其中的 AGENTS.md，按指引在独立管理环境安装依赖并完成兼容性、环境和评测状态检查。不要修改我的训练环境。
4. 告诉我项目路径和检查结果。确认模型、数据集和评测条件后，帮我接入模型并复现候选基线。提交评测报告，等我审核批准后再冻结协议、开展正式实验。
```

这个仓库同时维护框架和模板生成器。精简项目只保留四个文件与四个业务目录，另有本地 Git 元数据。查看[用户说明](docs/template/README.md)和[科研规范](docs/template/AGENTS.md)。

**已有实验的项目**可以先用独立管理环境中的 v0.5.0 检查旧目录。将路径换成实际课题目录。以下命令只读，不安装、迁移或改写项目。检查失败时暂停写入并核对报告。

```powershell
research --version
research --workspace "E:\code\MyResearch" update --check --json
research --workspace "E:\code\MyResearch" update --dry-run
research --workspace "E:\code\MyResearch" agent-guide
```

## 快速上手

**已有精简模板 ZIP** 时解压并打开其中的项目目录，直接交给 Agent 或按下方步骤安装。GitHub 自动打包的源码包含开发工具。要从源码创建项目，在克隆目录用单独的构建环境运行以下命令，需 Git 和 Python 3.9+。

```powershell
python -m pip install PyYAML "setuptools>=64" wheel
python scripts/init_project.py --name MyResearch --path ..
Set-Location ../MyResearch
```

**在科研项目根目录**使用独立管理环境。已有合适环境时跳过前两行。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
research version --json
research update --check --json
research agent-guide
research doctor --json
research eval status
```

如果 PowerShell 禁止激活脚本，可直接用 `.\.venv\Scripts\python.exe` 和 `.\.venv\Scripts\research.exe`。框架 wheel 位于 `configs/`，无需从 PyPI 获取框架。首次缺少 PyYAML 时需联网或提供本地依赖。每个训练环境也需能导入 PyYAML。

`doctor` 通过后，按下面的步骤登记模型和验收评测协议。正式训练前仍需人工审核。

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

**实线是本地流程，虚线是可选同步。** MLflow 离线时，训练和本地记账照常进行。服务恢复后，运行 `research sync` 补传。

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
4. 运行 `research run --list` 检查登记结果。每个训练环境需能导入 PyYAML。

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
    retention=cfg.get("retention"),
    parent_id=cfg.get("parent_id"), change=cfg["change"], hypothesis=cfg["hypothesis"],
) as tracker:
    for epoch in range(cfg["training"]["epochs"]):
        loss = train_epoch()
        y_val, pred_val = validate_model()
        tracker.log_metrics({"train_loss": loss}, step=epoch)
        tracker.log_predictions(y_val, pred_val, step=epoch)
    tracker.finish(checkpoint_path=ckpt_path)
```

正式消融在实验 YAML 中设置 `retention.is_ablation: true`，论文实验设置 `retention.is_formal_paper: true`。训练代码保存权重后，将实际路径交给 `finish`。仅声明模块不会自动保护权重。

主指标由统一评估器计算。已完成的实验通过 `log_experiment(..., validation_predictions=[(step, y_val, pred_val)], ...)` 重新评分。

## 正式训练前先验收评测框架

可在开发仓库运行 `python examples/demo_evaluation.py` 体验完整流程。演示在临时项目使用合成预测，自动清理。真实项目在登记模型后按[评测操作指南](docs/evaluation.md)执行。框架管理训练条件、统一评分、资源、统计与基线验收，沿用研究者选定的固定基准。

```powershell
research eval init --id protocol_v1
# 先按实际任务编辑 configs/protocols/protocol_v1.yaml 及实验配置
research eval validate
# 每个计划种子准备一份配置，分别运行下方候选命令
research run --candidate --model my_model --config configs/experiments/example_experiment.yaml
research eval status
# 由研究者审核报告，再填入该报告的 approval_digest
$approval = Read-Host "approval_digest"
research eval freeze --approve $approval
```

若检查返回 `recovery: retry_freeze`，暂停训练，按[冻结恢复步骤](docs/evaluation.md)核对原审批并补齐登记。其他错误停止写入。

新项目默认启用准入检查。候选不计入正式账本，冻结后才登记为可信 Baseline。后续正式训练省略 `--candidate`。旧项目运行 init 即可启用。

冻结后，基于基线配置创建 `add_a.yaml`，填写对应种子的 `parent_id`、`modules: [A]`、实际资源数值、假设和改动。预览通过后再执行。

```powershell
research run --model my_model --config configs/experiments/add_a.yaml --dry-run --json
research run --model my_model --config configs/experiments/add_a.yaml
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
# 在已记录模块的科研工作区，传入该轮任一实验编号
research graph exp_001 --json
```

自动生成的 `EXPERIMENT_GRAPH.md` 同时展示训练谱系和模块对照图。详见[接入示例与推荐规则](docs/experiment_protocol.md#4-模块对照图)。

## MLflow 与离线恢复

优先复用独立的 MLflow 环境。首次安装可运行 `conda create -n mlflow-server python=3.11 -y` 和 `conda run -n mlflow-server python -m pip install "mlflow>=2.14"`。若未自动识别，在环境映射中填写 `envs.mlflow_server` 的 Python 路径。

```powershell
research ui
```

打开终端输出的本机地址。母版默认 5000，独立项目通常从 5001 开始。另开终端执行 `research sync --dry-run` 预览，再运行 `research sync` 补传。

## 常用运维与 Agent 查询命令

```bash
# 查询历史（支持 --json 供 AI Agent 解析）
research best --json
research query --recent 10
research query --id exp_002
research query --compare exp_001 exp_002
research query --verdict discard
research query --failed
research query --keyword attention
research query --lineage exp_002
research graph exp_001 --json
research query --pending-sync --json

# 补传离线记录（幂等，同步状态写入 .research/sync_state.json）
research sync --dry-run
research sync

# 权重安全审计（默认 dry-run，不删除真实文件）
research clean

# 重建看板与谱系
research rebuild
```

## 在单仓库中开发与分发

以下操作只在源码仓库执行。默认初始化会生成独立的 Git main 仓库，无远程和初始提交。加 `--zip` 导出无 Git 元数据的精简模板，加 `--full` 创建带旧脚本、测试与文档的开发副本。目标必须不存在。默认从 5001 至 5100 选择端口，未预留，多项目并行时请明确配置不同端口。

```powershell
python scripts/check_clean.py --json
python scripts/init_project.py --name MyResearch --path .. --zip
python examples/demo_evaluation.py
python examples/demo_module_graph.py
python examples/demo_full.py --offline-only
python -m pytest -p no:cacheprovider tests -q
```

精简项目根目录为 `AGENTS.md`、`README.md`、`requirements.txt`、`.gitignore`、`configs/`、`models/`、`data/`、`runs/`。本机映射按需从 `configs/env.local.yaml.example` 创建。账本、修订、同步状态和 MLflow 存储在 `.research/` 下。首次正式入账生成看板，有关联时生成实验图。旧项目保留原路径。详见[版本说明](CHANGELOG.md)。

使用 `research doctor` 检查科研项目。命令可从子目录运行，跨项目用 `research --workspace <目录> doctor` 明确指定。发现环境变量与当前项目不一致时，应先核实。

## 开发仓库结构（完整模式）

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
