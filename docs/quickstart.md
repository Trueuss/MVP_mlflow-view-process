# 从精简工作区开始

已有实验时先读[旧项目兼容性指南](compatibility.md)。使用独立环境检查原目录，保留原有依赖和本地状态。

## 1. 获取项目

拿到精简模板 ZIP 时，解压后进入含有 `AGENTS.md`、`configs/` 的目录。可以直接让 Agent 阅读规范，检查环境并协助接入模型。模板不含 Git 历史，需要记录代码版本时执行 `git init -b main`，审查文件后提交。

如果手上是开发仓库，在管理或构建环境生成独立课题。PowerShell 示例需要 Git、Python 3.9+ 和 pip。

```powershell
python -m pip install -r requirements.txt
python scripts/init_project.py --name MyResearch --path ..
Set-Location ../MyResearch
```

默认生成的新目录有独立 Git 仓库。用 `--zip` 可以改为导出可分享的模板。用 `--full` 可创建含开发脚本的兼容副本。

## 2. 安装管理工具

从科研工作区根目录执行。激活已有独立管理环境时，可省略前两行。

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

框架 wheel 已随模板提供。缺少 PyYAML 时需要从包源安装。若无法激活，直接使用 `.\.venv\Scripts\python.exe` 和 `.\.venv\Scripts\research.exe`。Linux/macOS 的相应可执行文件位于 `.venv/bin/`。也可以运行 `python -m experiment_manager doctor`。

仅当 `research update --check --json` 明确返回 `recovery: retry_freeze` 时，暂停训练，用 `research eval status` 核对原报告和摘要。研究者确认原审批后，才可重试 `research eval freeze --approve <原摘要>`，随后重新检查兼容性和协议状态。禁止自动批准。其他错误停止写入，保留原件并核查备份。

## 3. 接入模型和验收基线

在 `configs/tracking.yaml` 确认项目名和 MLflow 端口。将训练入口放在 `models/my_model/train.py`，在 `configs/models.yaml` 登记模型。不同解释器通过本机的 `configs/env.local.yaml` 映射。训练环境需要 PyYAML，记录器由启动器提供。参见[科研工作区规范](template/AGENTS.md)和[评测指南](evaluation.md)。候选验收需要研究者审核报告。

## 4. 验收后的日常操作

在已冻结的消融项目中，准备好 `add_a.yaml`，将下方模型名与实验编号替换为自己的实际值。

```powershell
research run --model my_model --config configs/experiments/add_a.yaml --dry-run --json
research run --model my_model --config configs/experiments/add_a.yaml
research best --json
research graph exp_001 --json
research query --compare exp_001 exp_002
research clean
```

MLflow 可选。在独立服务环境中安装 MLflow 后，用 `research ui` 启动并访问输出的本机地址。离线期间的记录可以在另一个终端执行 `research sync --dry-run` 预览，再用 `research sync` 补传。用 `research rebuild` 从本地账本重建看板。

备份科研项目时请保留 `.research/`、`runs/` 和 `configs/protocols/`。它们包含本地状态，仅克隆 Git 仓库无法完整恢复实验。
