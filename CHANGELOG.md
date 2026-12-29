# 版本记录

## v0.3.0 · 2026-12-29

- **评测准入**。新项目需要先校验评分函数、按种子复现基线，经研究者审核后冻结。候选通过验收后才进入正式账本。沿用既有数据基准。
- **统一判优**。通过验证集预测计算主指标，检查训练配置、资源预算和种子。只有超过同组当前最优且改善幅度严格大于 `min_delta` 才判为 `keep`。
- **模块对照图**。同组同轮只差一个模块的实验自动建立对照，支持查询增减收益和下一轮建议。保留原训练谱系。建议仅用于提出假设，本版不计算模块交互效应。
- **模板与测试**。独立项目携带协议模板和两项隔离演示。MLflow 集成测试检查服务进程退出、端口释放及临时存储清理。

### 从 v0.2.0 升级

保留旧项目的配置、账本、修订、运行目录和权重。未设置 `evaluation_required` 且没有协议目录的旧项目仍可沿用原接口。启用前先接入 `log_predictions`，按[评测指南](docs/evaluation.md)为新一轮实验创建独立协议。旧记录不会自动成为获批基线。冻结后如升级导致代码校验失败，请恢复匹配版本或建立新协议。

### English

Version 0.3.0 introduces evaluator checks, per-seed baseline reproduction and researcher approval before formal runs in new projects. Validation predictions determine the primary score. Module graphs compare runs that differ by one module and suggest follow-up experiments. Suggestions are hypotheses. Interaction effects are outside this release. Live MLflow tests check process, port and temporary storage cleanup.

Keep existing configs, ledgers, amendments, runs and weights. Projects without both the `evaluation_required` setting and a protocols directory retain the legacy API. Before opting in, integrate `log_predictions` and follow the [evaluation workflow](README.en.md). Earlier results do not become verified baselines automatically. If an upgrade changes frozen code, restore the matching version or start a new protocol.
