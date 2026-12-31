"""Inspect, validate, approve or retire a project evaluation protocol."""
from __future__ import annotations

import argparse
import json

from experiment_manager.evaluation_protocol import Protocol, require
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import atomic_write_json, configure_utf8_console, resolve_workspace_root, workspace_lock


def execute(root, action, *, name="protocol_v1", approve=None, reason=""):
    if action == "status":
        return Protocol(root).report()
    registry = ExperimentRegistry(root)
    registry.load_records()
    with workspace_lock(root):
        protocol = Protocol(root)
        if action == "init":
            return protocol.initialize(name)
        if action == "validate":
            return protocol.validate()
        if action in ("archive", "invalidate"):
            report = protocol.retire("archived" if action == "archive" else "invalidated", reason)
            if registry.load_raw_records():
                rebuild_dashboards(root)
            return report
        require(action == "freeze", "Unknown evaluation command")
        if protocol.entry.get("status") == "frozen":
            protocol.load()
            protocol.check_registration(registry.load_records(), registry.load_sync_state())
        candidates = protocol.approve(approve)

    # Commit each approved run via the ordinary idempotent ledger path.
    ids = []
    for payload in candidates:
        row, _ = registry.commit_record(payload, is_baseline=True)
        require(row.get("verified_baseline") and row["status"] == "completed", "Invalid baseline record")
        atomic_write_json(root / row["run_dir"] / "result.json", row)
        ids.append(row["exp_id"])
    rebuild_dashboards(root)
    if protocol.entry.get("freeze_pending"):
        with workspace_lock(root):
            live = Protocol(root)
            require(live.id == protocol.id and live.entry.get("approval") == approve,
                    "Protocol changed during baseline registration")
            live.admit(False, allow_pending=True)
            require(not live.check_registration(registry.load_records(), registry.load_sync_state()),
                    "Incomplete baseline registration")
            if live.entry.pop("freeze_pending", None):
                atomic_write_json(live.path, live.state)
    return {"protocol_id": protocol.id, "status": "frozen", "baseline_ids": ids,
            "digest": protocol.fingerprint}


def main(argv=None):
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "validate", "status", "freeze", "invalidate", "archive"])
    parser.add_argument("--workspace")
    parser.add_argument("--id", default="protocol_v1")
    parser.add_argument("--approve", help="Exact approval_digest from the reviewed status report")
    parser.add_argument("--reason", default="")
    args = parser.parse_args(argv)
    try:
        report = execute(resolve_workspace_root(args.workspace), args.action, name=args.id,
                         approve=args.approve, reason=args.reason)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0
