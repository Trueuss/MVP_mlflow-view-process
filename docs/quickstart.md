# 快速上手 (Quickstart)

下列命令适用于 PowerShell。请先安装 Git 和 Python 3.9+。

## 1. 拉取并自检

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

## 2. 可选的本地 MLflow 服务

在独立环境安装 [MLflow 服务端](../README.md#mlflow-与离线恢复)。以下命令在科研副本中执行。

```bash
python scripts/start_mlflow.py
```

在浏览器打开启动器输出的本机地址。新项目默认从 5001 开始选择可用端口。

（Windows PowerShell 也可以直接运行 `.\scripts\start_mlflow.ps1`。）

## 3. 注册模型并映射虚拟环境

1. 在 `models/my_model/` 下放入训练脚本（可参考 [examples/minimal_pytorch.py](../examples/minimal_pytorch.py)）。
2. 在 `configs/models.yaml` 中添加条目（`code_dir`、`entrypoint`、`env`、`role`、`modifiable`）。
3. 在初始化时生成的 `configs/env.local.yaml` 中填入各虚拟环境的 `python` 路径。确保训练环境可导入 PyYAML。

## 4. 评测验收、正式实验与查询

先按照[评测框架与基线验收](evaluation.md)初始化协议、校验评估器、复现并审核基线。以下命令假设已经冻结协议，且准备好了单模块改动配置。

```bash
python scripts/run_model.py --list
python scripts/run_model.py --model my_model --config configs/experiments/add_a.yaml
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/query_experiments.py --graph exp_001 --json
python scripts/clean_checkpoints.py
```

若训练时 MLflow 未启动，记录会自动标记为 `pending_sync`；服务启动后运行：

```bash
python scripts/sync_mlflow.py
```

## 5. 运行隔离演示（不污染正式仓库）

```powershell
python examples/demo_module_graph.py
python examples/demo_full.py
```
