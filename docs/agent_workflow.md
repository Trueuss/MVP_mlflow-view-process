# AI Agent 标准科研工作流 (Agent Workflow)

本流程不绑定特定 AI Agent 平台（Claude Code、Codex、Cursor 等均可直接使用）。

## 典型迭代闭环

```text
1. 环境与目录自检  python scripts/doctor.py --json
   先验收评测协议  python scripts/evaluation.py status（见 docs/evaluation.md，未冻结仅做准备与复现）
2. 读规则与看板    AGENTS.md + docs/experiment_protocol.md + LEADERBOARD.md
3. 查历史与失败    scripts/query_experiments.py --best / --verdict discard / --failed --json
4. 定假设与改动    确定 parent_id、唯一核心改动 change、可验证假设 hypothesis
5. 就地改模型      仅修改 configs/models.yaml 中 modifiable: true 的 models/<model_id>/（严禁复制影子目录）
6. 统一入口运行    python scripts/run_model.py --model <model_id> --config configs/experiments/<cfg>.yaml
7. 复核与修订      必要时调用 amend_experiment() 追加 analysis / next_step（不覆写原行）
8. 汇报三行结论    exp_id+改动+指标+Δbase / 判定+证据 / 下一步单变量建议
```

## 给新会话 Agent 的推荐提示词模板

```text
先确认已进入独立科研项目，阅读 AGENTS.md、docs/evaluation.md 与 LEADERBOARD.md。
运行 python scripts/doctor.py --json 和 python scripts/evaluation.py status。
若未冻结，仅协助准备、诊断或复现候选，提交报告给研究者审核，禁止自行批准。
冻结后，消融实验还需查询 --graph <exp_id> --json，核对可比条件和全部启用模块。
通过 scripts/query_experiments.py --best --json 与 --failed --json 查清历史后，
在已登记且可修改的 models/<model_id>/ 内就地开展单变量实验（严禁新建未登记目录），
通过 scripts/run_model.py 运行，完成后严格按三行格式汇报。
```

## Agent 查询 Cheat Sheet

| 场景 | 命令 |
|---|---|
| 环境、目录白名单与模型登记自检 | `python scripts/doctor.py --json` |
| 协议状态与候选报告 | `python scripts/evaluation.py status` |
| 同轮模块增减对照和下一步建议 | `python scripts/query_experiments.py --graph exp_001 --json` |
| 查看已登记模型与虚拟环境映射 | `python scripts/run_model.py --list --json` |
| 查找各组最优 | `python scripts/query_experiments.py --best --json` |
| 回顾最近 10 次实验 | `python scripts/query_experiments.py --recent 10 --json` |
| 避免重复淘汰改动 / 排查报错 | `python scripts/query_experiments.py --verdict discard --json` / `--failed --json` |
| 对比父子实验差异 / 查看谱系 | `python scripts/query_experiments.py --compare exp_001 exp_002 --json` / `--lineage exp_002 --json` |
| 补传离线运行 | `python scripts/sync_mlflow.py --json` |
| 审查可清理权重 | `python scripts/clean_checkpoints.py --json` |
