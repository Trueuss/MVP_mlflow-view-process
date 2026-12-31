# 项目科研规范

在当前工作区就地开展研究，遵守本文件和研究者的项目约束。通用操作规范随框架分发，禁止用模板覆盖本文件。

## 首次接入

1. 在当前项目就地工作。确认 `configs/tracking.yaml`、课题名称和 `EXP_MANAGER_ROOT` 一致。严禁从此处再创建项目副本。不要把模型、原始数据、实验结果或凭据发到外部服务。
2. 使用单独的管理环境。若尚未安装框架，在项目根目录执行 `python -m venv .venv`，以该解释器执行 `python -m pip install -r requirements.txt`。已存在的环境先检查再复用。Windows 下解释器为 `.venv/Scripts/python.exe`，Linux/macOS 为 `.venv/bin/python`。下文 `research` 可替换为该解释器加 `-m experiment_manager`。禁止升级训练环境的 PyTorch、CUDA 或安装 MLflow。

## 每次会话

1. 执行 `research version --json` 和 `research update --check --json`。若不兼容，先报告原因，除下述经确认的冻结恢复外停止写入。不得擅自安装新版本或修改历史数据。
2. 执行 `research agent-guide` 获取当前引擎规范，再用 `research doctor --json` 和 `research eval status` 检查环境与评测状态。若命令不可用，先核实当前解释器与安装版本。
3. 读取已有看板，查询最优、失败和淘汰记录。未冻结时仅做准备、诊断和候选复现。真实协议必须由研究者审核对应报告和摘要后才能冻结。
4. 仅在 `models/<id>/` 管理登记模型，禁止复制影子目录。使用统一入口和验证集预测记账，不得泄露数据、手填主指标或擅自删除权重。

仅当 `research update --check --json` 明确返回 `recovery: retry_freeze` 时，暂停训练，用 `research eval status` 核对原报告和摘要。研究者确认原审批后，才可重试 `research eval freeze --approve <原摘要>`，随后重新检查兼容性和协议状态。禁止自动批准。其他错误停止写入，保留原件并核查备份。

## 研究者自定义约束

在此记录本项目的基准、模型限制和资源预算。
