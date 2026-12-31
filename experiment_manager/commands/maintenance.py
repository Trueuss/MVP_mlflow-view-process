"""Version, compatibility preview and runtime Agent guidance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..compatibility import inspect_workspace
from ..versions import FRAMEWORK_VERSION


def _summary(report):
    print(f"Research {FRAMEWORK_VERSION} | {report['workspace_root']}")
    print(f"Workspace {report.get('workspace_version')} ({report.get('layout')})"
          f" | schema {report.get('schema_version')} | evaluation {report.get('evaluation_version')}"
          f" | protocol {report.get('protocol_id')} ({report.get('protocol_status')})")
    if report.get("inferred_fields"):
        print("Inferred from legacy format: " + ", ".join(report["inferred_fields"]))
    print(f"Records: {report.get('records', '?')} | pending sync: {report.get('pending_sync', '?')}")
    print("Compatible (read-only check)" if report["ok"] else "Blocked")
    for item in report["warnings"] + report["errors"]:
        print(f"- {item}")


def _run(command, argv, commands=()):
    parser = argparse.ArgumentParser(prog=f"research {command}", description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true")
    if command == "update":
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--check", action="store_true", help="Check this engine against local data, offline.")
        mode.add_argument("--dry-run", action="store_true", help="Preview compatibility without installing or writing.")
    args = parser.parse_args(argv)
    report = inspect_workspace(args.workspace)
    if command == "update":
        report.update(action="dry-run" if args.dry_run else "check", changes=[],
                      target_framework=FRAMEWORK_VERSION)
        if args.dry_run:
            report["plan"] = {
                "decision": report.get("recovery") or ("reuse" if report["ok"] else "blocked"),
                "install": False, "migrate": False,
                "preserve": ["ledger", "amendments", "sync_state", "protocols", "runs", "AGENTS.md"],
            }
    if command == "agent-guide":
        if report.get("recovery") == "retry_freeze":
            next_step = ("冻结登记中断，暂停训练。用 research eval status 核对原报告，"
                         "由研究者确认原审批摘要后重试 research eval freeze --approve <原摘要>，"
                         "再运行 research update --check。禁止自动批准。")
        elif not report["ok"]:
            next_step = "兼容性检查失败。停止写入，核实报告中的版本与历史资料。"
        elif not report["models"]:
            next_step = "登记模型并核对训练环境。"
        elif report["protocol_status"] == "frozen":
            next_step = "查询实验历史和失败记录，核对预算后预检本轮改动。"
        elif report["protocol_status"] == "validating":
            next_step = "检查缺失种子与候选报告，提交研究者审核。"
        elif report["protocol_status"] == "draft":
            next_step = "核对评测条件后运行 research eval validate。"
        else:
            next_step = "核对已有评测基准，准备新协议。保留历史版本。"
        guide = Path(__file__).resolve().parents[1] / "agent_guide.md"
        report.update(next_step=next_step, commands=sorted(commands), guide=guide.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _summary(report)
        if command == "update":
            print("Offline preview only. No package installation, migration or file changes.")
            if args.dry_run:
                print("Plan: " + report["plan"]["decision"] + " | Preserve: " + ", ".join(report["plan"]["preserve"]))
        if command == "agent-guide":
            print(report["next_step"])
            print("Commands: " + ", ".join(report["commands"]))
            print(report["guide"])
    return 0 if report["ok"] else 1


def version(argv):
    return _run("version", argv)


def update(argv):
    return _run("update", argv)


def agent_guide(argv):
    from ..cli import COMMANDS
    return _run("agent-guide", argv, COMMANDS)
