"""Inspect, validate, approve or retire a project evaluation protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_manager.evaluation_protocol import Protocol, require
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import atomic_write_json, configure_utf8_console, resolve_workspace_root, workspace_lock


def execute(root, action, *, name="protocol_v1", approve=None, reason=""):
    if action == "status":
        return Protocol(root).report()
    with workspace_lock(root):
        protocol = Protocol(root)
        if action == "init":
            return protocol.initialize(name)
        if action == "validate":
            return protocol.validate()
        if action in ("archive", "invalidate"):
            report = protocol.retire("archived" if action == "archive" else "invalidated", reason)
            if (root / "experiments.jsonl").is_file() and (root / "experiments.jsonl").stat().st_size:
                rebuild_dashboards(root)
            return report
        require(action == "freeze", "Unknown evaluation command")
        candidates = protocol.approve(approve)

    # Commit each approved run via the ordinary idempotent ledger path.
    registry = ExperimentRegistry(root)
    ids = []
    for payload in candidates:
        row, _ = registry.commit_record(payload, is_baseline=True)
        require(row.get("verified_baseline") and row["status"] == "completed", "Invalid baseline record")
        atomic_write_json(root / row["run_dir"] / "result.json", row)
        ids.append(row["exp_id"])
    rebuild_dashboards(root)
    return {"protocol_id": protocol.id, "status": "frozen", "baseline_ids": ids,
            "digest": protocol.fingerprint}


def main():
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "validate", "status", "freeze", "invalidate", "archive"])
    parser.add_argument("--workspace")
    parser.add_argument("--id", default="protocol_v1")
    parser.add_argument("--approve", help="Exact approval_digest from the reviewed status report")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    try:
        report = execute(resolve_workspace_root(args.workspace), args.action, name=args.id,
                         approve=args.approve, reason=args.reason)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
