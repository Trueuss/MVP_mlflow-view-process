# 系统架构说明 (Architecture)

## 核心原则

1. **固定目录契约**：顶层目录白名单与 `models/` 注册表由代码校验，防止长期实验中目录散乱。
2. **环境彻底解耦**：MLflow 服务端运行在独立环境，所有客户端统一使用纯标准库 REST v2.0 通信，训练环境零 `mlflow` 依赖。
3. **单一事实源与职责分离**：
   - `experiments.jsonl`：不可变运行事实（仅追加）。
   - `experiments_amendments.jsonl`：仅保存人工/Agent 的研究级后验修订（`analysis`、`next_step`、`status="invalid"`、`retain_checkpoint`）。
   - `tracking/sync_state.json`：仅保存 MLflow 同步状态映射，批量补传时结束统一落盘一次。

## 模块职责

```text
exp_logger.py (统一门面 / 直接运行重建看板)
  └── experiment_manager/
        ├── workspace.py           目录白名单审计、configs/models.yaml 注册表、本机环境与 MLflow 命令动态探测
        ├── evaluation_protocol.py  评测协议、预算校验、候选复现、审核摘要与冻结快照
        ├── evaluator.py           评估器自检、验证预测评分与主指标选择
        ├── module_graph.py        同组单模块对照、局部增益与下一轮建议
        ├── utils.py               路径安全校验、跨线程/进程锁、Windows 原子写入重试、Git/代码摘要、完整划分摘要、脱敏
        ├── registry.py            追加式账本、非破坏性修订叠加、8 维可比性分组判优、多种子汇总、批量 sync_state 更新
        ├── mlflow_backend.py      单一纯标准库 MLflow REST v2.0 客户端 + 安全 Artifact 拦截 + 幂等补传
        ├── leaderboard.py         自动生成分组 LEADERBOARD.md
        ├── lineage.py             自动生成 EXPERIMENT_TREE.md（文本树 + Mermaid + 缺失父节点/循环检测）
        ├── checkpoint_manager.py  判定与保护解耦 + 越界/符号链接/后缀/目录校验 + 默认 dry-run
        ├── query.py               Agent 友好的结构化查询 API 与 CLI（人类可读 + JSON）
        └── tracker.py             ExperimentTracker 上下文管理器、模型登记护栏、log_experiment、amend_experiment
```

## 数据流

1. 先按[评测指南](evaluation.md)校验协议和已知答案。通过 `run_model.py --candidate` 逐个复现种子，候选结果暂存于运行目录。研究者审核、冻结后，按原 `run_uid` 登记各个基线。
2. 正式运行时，`scripts/run_model.py --model <model_id> --config <配置路径>` 核对模型登记和冻结条件，按环境映射启动训练。训练入口用 `ExperimentTracker.log_predictions` 传入验证标签与预测，由评估器计算主指标。
3. 记录器在锁内分配 `exp_id`，按可比组判优并追加到账本。排行榜与训练谱系可从本地记录重建。模块图在同一基线轮次内找出相差一个模块的可比实验，独立于 `parent_id`。
4. MLflow 在线时同步运行，离线时保留 `pending_sync`。恢复后 `scripts/sync_mlflow.py` 按 `tags.project_id + tags.run_uid` 查重，补齐参数、指标和安全附件，批量写回 `tracking/sync_state.json`。
