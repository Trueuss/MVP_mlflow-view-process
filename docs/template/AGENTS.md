# 科研工作区操作规范

## 第一次打开

1. 在当前项目就地工作。确认 `configs/tracking.yaml`、课题名称和 `EXP_MANAGER_ROOT` 一致。严禁从此处再创建项目副本。不要把模型、原始数据、实验结果或凭据发到外部服务。
2. 使用单独的管理环境。若尚未安装框架，在项目根目录执行 `python -m venv .venv`，以该解释器执行 `python -m pip install -r requirements.txt`。已存在的环境先检查再复用。Windows 下解释器为 `.venv/Scripts/python.exe`，Linux/macOS 为 `.venv/bin/python`。下文 `research` 可替换为该解释器加 `-m experiment_manager`。禁止升级训练环境的 PyTorch、CUDA 或安装 MLflow。
3. 每次进入先执行 `research doctor --json` 和 `research eval status`。若尚未登记模型，询问缺少的模型来源、数据基准、验证指标和基线参考值，说明接入步骤。结构检查通过不代表评测已获批。
4. 顶层业务目录仅用 `models/`、`data/`、`configs/`、`runs/`。框架自行维护 `.research/`。模型固定在 `models/<id>/`，不复制变体目录。登记到 `configs/models.yaml`，参考下例。只读模型设为 `modifiable: false`，禁止改动。按需从 `configs/env.local.yaml.example` 创建不提交的本机映射，训练解释器需提供 PyYAML。

```yaml
models:
  my_model:
    code_dir: models/my_model
    entrypoint: models/my_model/train.py
    env: env_model_a
    role: proposed
    modifiable: true
```

## 评测先行

- 新课题运行 `research eval init --id protocol_v1`。在 `configs/protocols/protocol_v1.yaml` 固定训练条件、验证指标及方向、已知答案、资源范围、种子、改善阈值与基线容差。沿用已有权威基准。禁止泄露、改划分或使用测试集调参。
- 按 `configs/experiments/example_experiment.yaml` 为每个种子准备配置，核实实际参数量并使 project 与课题名一致。消融用 ablation 和全部启用模块，空集填 `modules: []`。跨模型 comparison 省略实验配置的 modules。
- 训练入口通过环境变量 `EXP_CONFIG_PATH` 读取 YAML。使用下方接口接入已有训练循环。训练和验证函数由真实项目提供。禁止手填主指标、最佳轮次或将原始标签写入配置。

```python
import os
from pathlib import Path
import yaml
from exp_logger import ExperimentTracker

cfg = yaml.safe_load(Path(os.environ["EXP_CONFIG_PATH"]).read_text(encoding="utf-8"))
with ExperimentTracker(
    project=cfg["project"], experiment=cfg["experiment"], protocol=cfg["protocol"],
    config=cfg["training"], resources=cfg["resources"], modules=cfg.get("modules"),
    parent_id=cfg.get("parent_id"), hypothesis=cfg["hypothesis"], change=cfg["change"],
    retention=cfg.get("retention"),
) as tracker:
    for epoch in range(cfg["training"]["epochs"]):
        train_epoch()
        truth, predictions = validate_model()
        tracker.log_predictions(truth, predictions, step=epoch)
```

- 先执行 `research eval validate`。逐种子执行 `research run --candidate --model my_model --config configs/experiments/baseline.yaml`，再执行 `research eval status`。未冻结时仅可准备、诊断和复现候选。
- 提交完整报告和 approval_digest 由研究者审核。只有研究者明确批准对应摘要后才可执行 `research eval freeze --approve <摘要>`。不得自动批准、放宽阈值或绕过准入。冻结后核对基线。变更口径须归档旧协议并启用新 ID。作废前先报告影响并征得确认。

## 每轮实验

- 阅读已有看板，查询 `research best --json`、`research query --failed --json`、`research query --verdict discard --json` 和 `research graph exp_001 --json`（消融时换成相关编号）。说明 parent_id、假设与单一改动，禁止无理由重复失败实验。
- 统一用 `research run --model my_model --config configs/experiments/add_a.yaml --dry-run --json` 预检，通过后去掉末尾两个选项执行。禁止额外参数覆盖协议，禁止覆盖历史运行。
- 核对账本、看板及已有的模块图。通过 `amend_experiment()` 追加分析，严禁手改账本、协议快照与自动报告。保留负结果。局部增益与全组判优分开解释，建议仅作为假设。正式消融和论文权重明确标记保护。仅用 `research clean` 预览，未经确认禁止删除权重。
- MLflow 离线时继续本地记录，恢复后用 `research sync --dry-run` 核对再补传。禁止上传权重、原始数据及凭据。

正式实验结束只汇报三行。第一行给出编号、父实验、改动、主指标及相对基线变化。第二行给出判定或运行状态及证据。第三行建议下一步单一改动。
