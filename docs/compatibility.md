# 用新版框架检查已有课题

v0.5.0 提供离线兼容性检查。检查对象是正在运行的框架和指定的本地项目。命令不查询 GitHub，不安装软件，不迁移文件，也不执行课题的评分脚本。

## 先在独立管理环境中试用

已有课题继续保留原管理环境、训练环境、依赖清单、AGENTS.md 和本地状态。下面的 PowerShell 示例从新版开发仓库运行，按实际情况替换课题路径。请勿在旧开发副本内用旧解释器执行。

```powershell
$project = 'E:\code\MyResearch'
python -B -m experiment_manager --version
python -B -m experiment_manager --workspace "$project" version --json
python -B -m experiment_manager --workspace "$project" update --check --json
if ($LASTEXITCODE -ne 0) { throw '请先核对兼容性报告' }
python -B -m experiment_manager --workspace "$project" update --dry-run
python -B -m experiment_manager --workspace "$project" agent-guide
```

已在独立管理环境安装 v0.5.0 wheel 时，可把 `python -B -m experiment_manager` 换成该环境的 `research`。用 `--version` 核对当前引擎。旧模板的 requirements.txt 会选择随附的旧版本。

- `version` 显示当前引擎、项目创建版本（若有）、历史写入版本、格式和评测状态。缺少标记时显示推断字段，无法确认的写入版本显示 unknown。
- `update --check` 成功时返回 0。冻结中断和数据异常均返回 1，只有前者提供恢复指引。兼容表示本机引擎可识别当前文件和活动评测证据。仍需用 `doctor` 和 `eval status` 另行核实环境与评测准入。待补传数据保留在本地。
- `update --dry-run` 另列复用、需恢复冻结或阻止的决定和保留项。两种模式都只读，未提供执行升级的命令。
- `agent-guide` 给出当前版本的可用命令和下一步建议。研究者自定义约束仍写在课题 AGENTS.md 内。
- 检查失败时除下述冻结恢复外停止写入，保留现场。核对工作区、旧环境、完整备份和报错文件。禁止手工重写历史格式、摘要或审批信息。恢复前先在副本核验。检查不验证权重、原始数据、远端 MLflow 状态或每个归档协议的外部文件。

仅当 `research update --check --json` 明确返回 `recovery: retry_freeze` 时，暂停训练，用 `research eval status` 核对原报告和摘要。研究者确认原审批后，才可重试 `research eval freeze --approve <原摘要>`，随后重新检查兼容性和协议状态。禁止自动批准。其他错误停止写入，保留原件并核查备份。

## 四个独立版本

| 标记 | v0.5.0 的解释 |
|---|---|
| framework_version | 当前运行或写入记录的引擎版本。创建版本 created_with 保持不变 |
| workspace_version | 1，支持 legacy 和 compact 两套原有路径，禁止手动切换 |
| schema_version | 1，新记录和修订带版本，历史行原样保留。缺失 modules 不推断为空集 |
| evaluation_version | 1，评测实现版本。每个课题仍用 protocol_id 和摘要区分具体口径 |

旧版缺少格式标记时按已知第 1 版读取。未知格式、重复身份、损坏的 JSONL 或同步状态、缺失的活动基线及评测证据不匹配都会阻止检查通过。主账本只追加，不因引擎升级重新判优。详见[评测指南](evaluation.md)。

## 维护与验证

`tests/fixtures/` 中两份合成样本由 v0.3.0 完整布局和 v0.4.0 精简布局的标签源码生成，分别覆盖 LF 和 CRLF。样本只保存测试需要的文件内容和模拟权重路径。测试解包到临时目录，逐文件核对只读检查，验证重建、同组续记、编号和重复提交。正常测试不需要 Git 标签或网络。

```powershell
python -B -m pytest -p no:cacheprovider tests/test_compatibility.py tests/test_compact_workspace.py -q
```

只有维护样本时才从含原始标签的开发仓库执行 `python -B tests/generate_history.py`，它会重新生成两份样本。评测规则有变动时，先审查历史语义及兼容范围，保留旧样本做回归。不得只替换散列值来绕过检查。
