# 版本记录

## v0.5.0 · 2026-12-31

- 分别记录引擎、工作区、账本格式和评测实现版本。旧项目按原有布局续记，不回填历史行。
- 增加 `research version`、`research update --check`、`research update --dry-run` 和 `research agent-guide`。本版只提供离线检查与预览，未实现自动安装、迁移或回滚。参见[旧项目检查步骤](docs/compatibility.md)。
- 新协议单独校验评分器和评测规则。对 v0.3.0 和 v0.4.0 的已知历史指纹保留原摘要与分组，并使用两版合成工作区回归测试。
- 父实验在预检和训练启动前校验。冻结中断时提供经人工确认的恢复路径。中英文接入示例传递权重保留配置。

### English

Version 0.5.0 separates engine, workspace, record and evaluation versions. The new commands inspect local compatibility, preview reuse and provide agent guidance. Known evaluation fingerprints from v0.3.0 and v0.4.0 retain their approved identities. Parent IDs are checked before launch. Interrupted freezes require confirmation of the original approval before retrying. The training examples now pass checkpoint retention settings. No automatic installation, migration or rollback is included.

## v0.4.0 · 2026-12-30

- 单仓库生成精简科研项目，默认创建独立 Git 工作区。`--zip` 打包供分发，`--full` 保留完整开发副本。
- 项目随附固定版本的 wheel。统一入口 `research` 与原脚本复用命令实现，保留 `from exp_logger import ExperimentTracker`。
- 精简项目按需生成本地账本、同步状态、看板和实验图。原布局继续按旧路径读写，不自动迁移旧项目。详见[路径对照](docs/architecture.md)。
- 生成模板时需要 pip、PyYAML、setuptools 和 wheel。使用模板时管理环境安装随附的依赖清单，训练环境需提供 PyYAML。

### English v0.4.0

Version 0.4.0 creates a compact workspace by default with a pinned wheel and a unified `research` CLI. Use `--zip` for distribution or `--full` for the developer layout. Local state and dashboards appear on demand. Existing workspaces retain their original paths. Do not switch the layout flag on an existing ledger. Back up `.research/`, `runs/` and protocol state separately from Git.

## v0.3.0 · 2026-12-29

- **评测准入**。新项目需要先校验评分函数、按种子复现基线，经研究者审核后冻结。候选通过验收后才进入正式账本。沿用既有数据基准。
- **统一判优**。通过验证集预测计算主指标，检查训练配置、资源预算和种子。只有超过同组当前最优且改善幅度严格大于 `min_delta` 才判为 `keep`。
- **模块对照图**。同组同轮只差一个模块的实验自动建立对照，支持查询增减收益和下一轮建议。保留原训练谱系。建议仅用于提出假设，本版不计算模块交互效应。
- **模板与测试**。独立项目携带协议模板和两项隔离演示。MLflow 集成测试检查服务进程退出、端口释放及临时存储清理。

### 从 v0.2.0 升级

保留旧项目的配置、账本、修订、运行目录和权重。未设置 `evaluation_required` 且没有协议目录的旧项目仍可沿用原接口。启用前先接入 `log_predictions`，按[评测指南](docs/evaluation.md)为新一轮实验创建独立协议。旧记录不会自动成为获批基线。冻结后如升级导致代码校验失败，请恢复匹配版本或建立新协议。

### English (v0.3.0)

Version 0.3.0 introduces evaluator checks, per-seed baseline reproduction and researcher approval before formal runs in new projects. Validation predictions determine the primary score. Module graphs compare runs that differ by one module and suggest follow-up experiments. Suggestions are hypotheses. Interaction effects are outside this release. Live MLflow tests check process, port and temporary storage cleanup.

Keep existing configs, ledgers, amendments, runs and weights. Projects without both the `evaluation_required` setting and a protocols directory retain the legacy API. Before opting in, integrate `log_predictions` and follow the [evaluation workflow](README.en.md). Earlier results do not become verified baselines automatically. If an upgrade changes frozen code, restore the matching version or start a new protocol.
