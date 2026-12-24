# 快速上手 (Quickstart)

本指南使用跨平台命令（Windows PowerShell / Linux / macOS 通用）。

## 1. 拉取并自检

```bash
git clone <your-repo-url>
cd <project-root>
pip install -e .
python scripts/doctor.py --json
```

## 2. 启动本地 MLflow 服务

```bash
python scripts/start_mlflow.py
```

打开浏览器访问：<http://127.0.0.1:5000>

（Windows PowerShell 也可以直接运行 `.\scripts\start_mlflow.ps1`。）

## 3. 注册模型并映射虚拟环境

1. 在 `models/my_model/` 下放入训练脚本（可参考 [examples/minimal_pytorch.py](../examples/minimal_pytorch.py)）。
2. 在 `configs/models.yaml` 中添加条目（`code_dir`、`entrypoint`、`env`、`role`、`modifiable`）。
3. 复制 `configs/env.local.yaml.example` 为 `configs/env.local.yaml`，填入各虚拟环境的 `python` 路径。

## 4. 启动实验与查询结果

```bash
python scripts/run_model.py --list
python scripts/run_model.py --model my_model --config configs/experiments/example_experiment.yaml
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/clean_checkpoints.py
```

若训练时 MLflow 未启动，记录会自动标记为 `pending_sync`；服务启动后运行：

```bash
python scripts/sync_mlflow.py
```

## 5. 运行隔离演示（不污染正式仓库）

```bash
python examples/demo_full.py
```
