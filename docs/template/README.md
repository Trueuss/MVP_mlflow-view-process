# 我的科研工作区

打开这个目录，把下面这句话发给 Agent 即可开始。

> 请先读 AGENTS.md，检查工作区和管理环境，帮我接入模型，确定评测条件并复现基线。把验收报告交给我审核，确认后再开始正式实验。

## 手动启动（可选）

在独立的 Python 3.9+ 管理环境中，从本目录运行以下命令。框架安装包随项目提供，缺少 PyYAML 时 pip 需要下载它。请勿在已有深度学习环境中升级依赖。

```powershell
python -m pip install -r requirements.txt
research doctor --json
research eval status
```

模型放入 `models/`，数据放入 `data/`，配置集中在 `configs/`，运行结果保存在 `runs/`。先在 `configs/tracking.yaml` 确认课题名和本机端口。

## 查看结果

用 `research best` 查看最优实验，用 `research graph exp_001` 查看模块增减。通过审核的首条实验生成 `LEADERBOARD.md`，形成关联后生成 `EXPERIMENT_GRAPH.md`。

可选的 `research ui` 使用独立 MLflow 环境。离线实验可以用 `research sync` 补传。请备份 `.research/`、`runs/` 和 `configs/protocols/`，仅复制 Git 仓库无法恢复完整实验历史。
