"""Idempotently backfill offline/pending experiment records to MLflow via REST v2.0."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.mlflow_backend import MLflowBackend
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.utils import configure_utf8_console


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Sync pending local experiments to MLflow idempotently.")
    parser.add_argument("--workspace", default=None, help="Workspace root directory.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow Tracking Server URI.")
    parser.add_argument("--run-uid", default=None, help="Sync only a single run_uid.")
    parser.add_argument("--dry-run", action="store_true", help="Preview what would be synced without writing.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    registry = ExperimentRegistry(workspace_root=args.workspace)
    backend = MLflowBackend(
        tracking_uri=args.tracking_uri,
        workspace_root=registry.workspace_root,
        config=registry.config,
    )
    summary = backend.sync_all_pending(registry, run_uid=args.run_uid, dry_run=args.dry_run)

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        if not summary["ok"]:
            print(f"[ERROR] {summary.get('error', 'Sync completed with failures')}")
        print(
            f"MLflow Sync ({summary['tracking_uri']}, mode={summary['backend_mode']}, dry_run={summary.get('dry_run', False)}): "
            f"synced={summary['synced_count']}, skipped={summary['skipped_count']}, failed={summary['failed_count']}"
        )
        for item in summary.get("synced", []):
            print(
                f"  - {item['exp_id']} ({item['action']}) -> mlflow_run_id={item.get('mlflow_run_id') or 'dry-run'} "
                f"params={item.get('params_uploaded', 0)} metrics={item.get('metric_points_uploaded', 0)}"
            )
        for err in summary.get("failed", []):
            print(f"  ! {err['exp_id']} failed: {err['error']}")

    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
