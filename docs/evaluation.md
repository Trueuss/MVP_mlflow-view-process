# 评测框架与基线验收

正式实验从评测协议开始。框架只管理训练条件、验证指标、资源预算、统计规则和 Baseline 验收。请直接使用所选任务的固定评测集或官方基准。无需额外准备数据清单、划分摘要或预处理脚本。已有实验的 dataset、split 等字段继续作为分组标识。

## 1. 可选的开发仓库演示

```powershell
python examples/demo_evaluation.py
```

该命令仅在源码仓库执行。精简项目直接从第 2 步开始。演示会创建临时 Git 项目，登记一个 CPU 示例入口，使用已知答案检查评分、复现候选和冻结，随后运行一次加模块的对照。临时目录随演示结束清理。分数来自合成预测。仅这个演示自动确认，真实项目必须由研究者审核。

## 2. 建立协议

在独立科研工作区登记模型和本地环境。使用 `configs/models.yaml` 中的模型 ID，确保对应脚本存在。运行以下命令。

```powershell
research doctor --json
research eval init --id protocol_v1
```

编辑生成的 `configs/protocols/protocol_v1.yaml`。请在跑候选前确定以下条件。

| 范围 | 冻结规则 |
|---|---|
| 训练 | `training.fixed` 固定 epochs 和你指定的参数。实际训练参数除 seed 外必须与 fixed、tunable 的键完全一致。消融模式 ablation 固定同一模型，仅改变模块。comparison 允许不同登记模型使用相同的离散 tunable 候选集，例如从 fixed 移除 lr 并声明 `tunable: {lr: [0.001, 0.0005]}`。 |
| 评估 | 主指标必须以 `val_` 开头。按 `best` 选择最优验证轮次，平局取最早一次，或按 `last` 取最后一次上报。验证轮次从 0 开始，递增且小于 epochs。只传验证集输出。 |
| 资源 | `resources` 至少包含正整数参数量闭区间。可增加同单位的 flops、peak_memory_mb 等数值区间。每次上报的资源项必须完整匹配。 |
| 统计 | `seeds` 声明种子集合，候选须覆盖全部种子且每个只登记一次。`min_runs` 约束同配置多种子汇总的最少不同种子数。单种子分别判优，汇总使用均值、样本标准差和有效数。只有提升严格超过 `min_delta` 才判 keep。 |
| 基线 | 指定 model、初始 modules、参考指标 reference 和绝对容差 tolerance。全部种子验证分数的均值与参考值偏差不超过容差才可冻结。先确认来自相同评测口径的参考值。 |

`max_trials` 对每个模型、种子限制已入账的不同训练配置数，含基线。相同配置重复运行不增加配置数。启动前与写账时均检查，未对并发任务做 GPU 调度或预留名额。消融时以 `modules: []` 表示空模块集合。模型对比模式省略实验配置中的 modules，基线协议中的 modules 设为空列表。

### 统一 Evaluator

- accuracy 使用整数或字符串类别 ID。macro_f1 额外指定固定 `labels: [0, 1]`，无真实样本且无预测的类别计 0。两者越高越好。
- mae、mse 接收有限标量，越低越好。更换指标时同步更新主指标名、方向、参考值、容差及已知答案。
- 其他任务可设 `metric: custom` 与 `file: configs/task_metric.py`，实现 `evaluate(truth, predictions)` 返回有限数值。自定义文件会在本机执行，只使用已审核的可信代码。每次评分执行该文件，不依赖当前工作目录。外部依赖文件需要显式列入 `locked_files`。
- `evaluation.check` 使用小型合成输入和手算的 expected。验证时直接调用正式评分函数。该样例会写入协议快照，禁止使用真实敏感数据。训练时的标签和预测只在内存评分，框架不将其写到账本或 MLflow。

## 3. 候选复现与冻结

使用 `configs/experiments/example_experiment.yaml` 作为实验配置起点，修改为真实条件。每个种子准备一份配置。资源数值由训练代码核实，例如 PyTorch 使用 `sum(p.numel() for p in model.parameters())`，与计划不符时应停止。训练示例见 [minimal_pytorch.py](../examples/minimal_pytorch.py)，请替换其中的合成预测并按需开启 MLflow。

```powershell
research eval validate
research run --candidate --model my_model --config configs/experiments/example_experiment.yaml
research eval status
```

validate 核对配置、登记模型入口及已知答案，进入 validating。候选复现可使用训练环境，结果暂存 `runs/.../candidate.json`，不参与排名、图或 MLflow。status 输出 JSON 报告，包含每个种子的候选记录、缺失种子、均值、标准差、通过状态和审核摘要。候选验证失败后请调查原因，禁止为迎合分数放宽口径。修改草案后重新 validate 将清空当前候选引用，旧记录仍保留。可直接作废后新建版本。

研究者核对报告，确认后将该次报告的完整 `approval_digest` 传入下列命令。不要用脚本自动批准真实项目。

```powershell
$approval = Read-Host "approval_digest"
research eval freeze --approve $approval
```

冻结时复查摘要和候选文件。按原 run_uid 将获批的候选登记为 verified_baseline，每个种子一个基线，等待常规 MLflow 补传。复制工作区时请保留协议状态和运行记录。

### 冻结中断恢复

从 v0.5.0 起，审批写入后到全部基线登记、看板重建完成前，状态报告显示 `freeze_pending`。检查会列出尚未登记的种子，已登记的运行按 run_uid 去重。即使缺失种子列表为空，也可能尚未完成收尾。

仅当 `research update --check --json` 明确返回 `recovery: retry_freeze` 时，暂停训练，用 `research eval status` 核对原报告和摘要。研究者确认原审批后，才可重试 `research eval freeze --approve <原摘要>`，随后重新检查兼容性和协议状态。禁止自动批准。其他错误停止写入，保留原件并核查备份。没有中断标记的旧项目若缺失基线，不能据此认定为冻结中断。

## 4. 正式训练

由基线配置另建 `configs/experiments/add_a.yaml`，在 ablation 模式设置 `modules: [A]`、实际参数量和对应种子的 parent_id。其余条件保持不变。

```powershell
research run --model my_model --config configs/experiments/add_a.yaml --dry-run --json
research run --model my_model --config configs/experiments/add_a.yaml
research graph exp_001 --json
research sync
```

正式入口禁止额外 CLI 覆盖参数。训练过程调用 `tracker.log_predictions(y_val, pred_val, step=epoch)`。其他辅助指标使用 `log_metrics`。禁止传入手填的主指标或最佳轮次。导入已完成的运行时，使用 `log_experiment(..., metrics={}, validation_predictions=[(0, y_val, pred_val)], ...)`，同样需要已冻结的条件。多种子先用 `log_multiseed_summary` 汇总相同种子集合的已验收基线，再汇总改动组。

## 5. 版本与边界

```powershell
# 两种结束方式选一种
research eval archive --reason "本轮研究结束"
research eval invalidate --reason "评估口径存在错误"
# 结束后建立新版本
research eval init --id protocol_v2
```

状态和冻结快照位于 `configs/protocols/state.json`。归档后历史可查，作废后该协议的已完成实验在本地视图标为 invalid，退出排名，原始账本和远端历史保留。协议 ID 不能复用。

v0.5.0 新协议校验解析后的 YAML、评测实现版本、内置评分器和评测规则、自定义评分文件以及 locked_files 指定的文件。正式准入还会核对审批摘要、快照和候选证据。保留候选运行目录。不要锁定需要修改的模型变体。普通日志代码变更不再改变新协议摘要。

旧协议只有在已知发布版指纹与当前已审核评测实现匹配时才沿用旧摘要。未知实现或证据变化会阻止检查通过。保留原件，核实旧环境和备份，必要时另建协议。详见[兼容性指南](compatibility.md)。

`research doctor` 的 ok 表示工作区结构正常，评测状态单独看 evaluation。新模板默认要求冻结。未配置 evaluation_required 且没有协议目录的历史项目仍可使用旧接口，运行 init 后启用准入。冻结用于检测变化及记录研究者确认，不能验证操作者身份、实际硬件、外部脚本内部行为或传入的预测是否来自指定验证集。
