"""One-shot workspace structure & environment self-check for AI Agents and humans."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import socket
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.mlflow_backend import MLflowBackend
from experiment_manager.evaluation_protocol import Protocol, required
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.utils import (
    configure_utf8_console,
    get_git_info,
    load_tracking_config,
    resolve_workspace_root,
)
from experiment_manager.workspace import check_workspace_structure, find_mlflow_command


def _check_writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".doctor_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        try:
            return s.connect_ex((host, port)) == 0
        except OSError:
            return False


def run_doctor(workspace_root: str | Path | None = None) -> dict[str, Any]:
    ws = resolve_workspace_root(workspace_root)
    cfg = load_tracking_config(ws)
    mlf_cfg = cfg.get("mlflow", {})
    host = str(mlf_cfg.get("host") or "127.0.0.1")
    port = int(mlf_cfg.get("port") or 5000)
    tracking_uri = str(mlf_cfg.get("tracking_uri") or f"http://{host}:{port}")

    structure = check_workspace_structure(ws, cfg)
    mlflow_cmd = find_mlflow_command(ws)
    backend = MLflowBackend(tracking_uri=tracking_uri, workspace_root=ws, config=cfg)
    reg = ExperimentRegistry(workspace_root=ws, config=cfg)
    records_count = len(reg.load_raw_records()) if reg.ledger_file.is_file() else 0
    git_info = get_git_info(ws)

    try:
        status = Protocol(ws).report()["status"] if required(ws) else "legacy"
    except (ValueError, OSError, KeyError, TypeError) as exc:
        status = f"blocked: {exc}"
    report = {
        "evaluation": {"status": status, "frozen": status == "frozen"},
        "ok": structure["ok"] and _check_writable(ws),
        "workspace_root": str(ws),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "has_pyyaml": importlib.util.find_spec("yaml") is not None,
            "has_psutil": importlib.util.find_spec("psutil") is not None,
            "has_pytest": importlib.util.find_spec("pytest") is not None,
        },
        "git": git_info,
        "ledger": {
            "exists": reg.ledger_file.is_file(),
            "raw_records": records_count,
        },
        "mlflow": {
            "tracking_uri": tracking_uri,
            "client_mode": backend.mode,
            "server_command": mlflow_cmd,
            "port_in_use": _port_open(host, port),
            "server_healthy": backend.check_health(timeout=0.8),
        },
        "structure": structure,
    }
    return report


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Audit workspace directory contract, models registry, and MLflow setup.")
    parser.add_argument("--workspace", default=None, help="Workspace root directory.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument("--strict", action="store_true", help="Return exit code 1 if any structure violation exists.")
    args = parser.parse_args()

    report = run_doctor(args.workspace)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        st = report["structure"]
        ml = report["mlflow"]
        print(f"=== Workspace Doctor ({'OK' if report['ok'] else 'ISSUES FOUND'}) ===")
        print(f"Workspace     : {report['workspace_root']}")
        print(f"Evaluation    : {report['evaluation']['status']}")
        print(
            f"Python        : {report['python']['version']} ({report['python']['executable']}) "
            f"[yaml={report['python']['has_pyyaml']}, psutil={report['python']['has_psutil']}]"
        )
        print(f"Git           : {report['git']['git_commit']} (available={report['git']['git_available']})")
        print(f"Ledger        : {report['ledger']['raw_records']} record(s)")
        print(
            f"MLflow        : uri={ml['tracking_uri']} | mode={ml['client_mode']} | "
            f"healthy={ml['server_healthy']} | cmd={' '.join(ml['server_command']) if ml['server_command'] else 'NOT FOUND'}"
        )
        print(f"Models        : {st['registered_models'] or '(none registered yet)'}")
        print(f"Local Envs    : {st['local_envs'] or '(none mapped yet)'}")
        if st["unauthorized_top_dirs"]:
            print(f"[!] Unauthorized top-level dirs : {', '.join(st['unauthorized_top_dirs'])}")
        if st["ghost_model_dirs"]:
            print(f"[!] Unregistered model dirs     : {', '.join(st['ghost_model_dirs'])}")
        if st["missing_registered_paths"]:
            print(f"[!] Missing registered paths    : {st['missing_registered_paths']}")
        if st["invalid_local_envs"]:
            print(f"[!] Invalid local env paths     : {st['invalid_local_envs']}")

    if args.strict and not report["ok"]:
        return 1
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
