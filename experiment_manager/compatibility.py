"""Offline, read-only compatibility inspection for the currently running engine."""
from __future__ import annotations

from pathlib import Path

from .evaluation_protocol import Protocol, require, required
from .registry import ExperimentRegistry
from .utils import load_tracking_config
from .versions import EVALUATION_VERSION, FORMATS, FRAMEWORK_VERSION
from .workspace import load_models_registry


def inspect_workspace(root: Path) -> dict:
    """Check supported formats and live evidence without running project code or contacting MLflow."""
    root = root.resolve()
    report = {
        "framework_version": FRAMEWORK_VERSION, "workspace_root": str(root),
        "supported": {**FORMATS, "evaluation_version": EVALUATION_VERSION},
        "read_only": True, "ok": False, "warnings": [], "errors": [],
    }
    try:
        cfg = load_tracking_config(root)
        report.update(layout=cfg["workspace"].get("layout", "legacy"),
                      created_with=cfg.get("created_with"),
                      inferred_fields=[key for key in FORMATS if key not in cfg],
                      **{key: cfg.get(key, 1) for key in FORMATS})
        reg = ExperimentRegistry(root)
        rows = reg.load_records()
        report.update(records=len(rows), models=len(load_models_registry(root)),
                      pending_sync=sum(r.get("sync_status") == "pending_sync" for r in rows),
                      writer_versions=sorted({str(r.get("framework_version", "unknown")) for r in rows}),
                      missing_modules=sum(r.get("modules") is None for r in rows))
        if report["missing_modules"]:
            report["warnings"].append("Records without modules are excluded from module comparisons.")
        if report["pending_sync"]:
            report["warnings"].append("Pending MLflow records remain local. Preview with research sync --dry-run.")

        protocol = Protocol(root)
        status = protocol.entry.get("status", "uninitialized" if required(root) else "legacy")
        report.update(protocol_id=protocol.id, protocol_status=status,
                      protocol_count=len(protocol.state["versions"]),
                      evaluation_version=protocol.entry.get("evaluation_version", 1) if protocol.id else None,
                      legacy_fingerprint=bool(protocol.entry.get("digest") and
                                              "evaluation_version" not in protocol.entry))
        if status in ("validating", "frozen"):
            # report() verifies the YAML, code, frozen snapshot and approval, without calling score().
            evaluation = protocol.report()
            if status == "frozen":
                require(evaluation["passed"], "Frozen baseline no longer passes evaluation.")
                missing = protocol.check_registration(rows, reg.load_sync_state())
                if evaluation["status"] == "freeze_pending":
                    report.update(protocol_status="freeze_pending", missing_baseline_seeds=missing,
                                  recovery="retry_freeze")
                    raise ValueError("Baseline registration incomplete. Review research eval status. "
                                     "Only after researcher confirmation retry research eval freeze "
                                     "--approve <original approval_digest>, then repeat update --check.")
        report["ok"] = True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
        report["errors"].append(str(exc))
    report["compatible"] = report["ok"]
    return report
