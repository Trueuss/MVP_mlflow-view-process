"""Unified CLI for an installed research workspace."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .commands import maintenance
from .commands import clean_checkpoints, doctor, evaluation, rebuild_dashboard, run_model, start_mlflow, sync_mlflow
from .query import run_query_cli
from .utils import configure_utf8_console, discover_workspace

COMMANDS = {
    "version": maintenance.version,
    "update": maintenance.update,
    "agent-guide": maintenance.agent_guide,
    "doctor": doctor.main,
    "eval": evaluation.main,
    "run": run_model.main,
    "query": run_query_cli,
    "best": run_query_cli,
    "graph": run_query_cli,
    "ui": start_mlflow.main,
    "sync": sync_mlflow.main,
    "clean": clean_checkpoints.main,
    "rebuild": rebuild_dashboard.main,
}


def main(argv=None) -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(
        prog="research", description="Manage a local research project.",
        epilog="Start with research doctor. Use research COMMAND --help for details.",
    )
    parser.add_argument("--version", action="version", version=f"research {__version__}")
    parser.add_argument("--workspace", type=Path, help="Project root (default: discover from current directory)")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    opts = parser.parse_args(argv)
    args = opts.args
    cmd = opts.command
    # Also accept the original per-command --workspace option.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--workspace", type=Path)
    local, args = selector.parse_known_args(args)
    if opts.workspace and local.workspace:
        parser.error("Specify --workspace only once")
    if cmd in ("graph", "best") and any(a in ("-h", "--help") for a in args):
        usage = "graph EXP_ID" if cmd == "graph" else "best [--group GROUP] [--model MODEL] [--dataset DATASET]"
        print(f"usage: research {usage} [--json] [--workspace PATH]")
        return 0
    if cmd in ("graph", "best"):
        args = ["--" + cmd, *args]
    try:
        if not any(a in ("-h", "--help") for a in args):
            specified = opts.workspace or local.workspace
            root = specified.expanduser().resolve() if specified else discover_workspace()
            if not (root / "configs/tracking.yaml").is_file():
                raise ValueError(f"Missing project configuration in {root}")
            args = ["--workspace", str(root), *args]
        return COMMANDS[cmd](args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        if "--json" in args:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"research: {exc}", file=sys.stderr)
        return 1
