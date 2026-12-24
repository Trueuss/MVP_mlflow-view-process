"""Safe checkpoint cleanup auditor and cleaner (dry-run by default)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.checkpoint_manager import CheckpointManager
from experiment_manager.utils import configure_utf8_console


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(
        description="Audit protected checkpoints and preview/clean unprotected exploratory discard weights."
    )
    parser.add_argument("--workspace", default=None, help="Workspace root directory.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Request actual deletion (requires --confirm-delete as well).",
    )
    parser.add_argument(
        "--confirm-delete",
        action="store_true",
        help="Explicit safety confirmation required alongside --execute.",
    )
    args = parser.parse_args()

    mgr = CheckpointManager(workspace_root=args.workspace)
    dry_run = not (args.execute and args.confirm_delete)
    report = mgr.clean(dry_run=dry_run, execute=args.execute, confirm_delete=args.confirm_delete)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    print(f"=== Checkpoint Audit (mode={report['mode']}) ===")
    print(f"Workspace         : {report['workspace_root']}")
    print(f"Candidates        : {len(report['candidates'])} (reclaimable: {report['reclaimable_human']})")
    print(f"Protected         : {len(report['protected'])}")
    print(f"Blocked (unsafe)  : {len(report['blocked'])}")
    print(f"Missing           : {len(report['missing'])}")

    if report["candidates"]:
        print("\n[Cleanup Candidates]")
        for item in report["candidates"]:
            print(
                f"  - {item['exp_id']} | {item['checkpoint_path']} | {item['size_human']} | "
                f"verdict={item['verdict']} | reason={', '.join(item['reasons'])}"
            )
    if report["protected"]:
        print("\n[Protected Checkpoints]")
        for item in report["protected"]:
            print(
                f"  - {item['exp_id']} | {item['checkpoint_path']} | {item['size_human']} | "
                f"verdict={item['verdict']} | protected_by={', '.join(item['reasons'])}"
            )
    if report["blocked"]:
        print("\n[Blocked Unsafe Paths]")
        for item in report["blocked"]:
            print(
                f"  ! {item['exp_id']} | {item['checkpoint_path']} | blocked={item['blocked_reason']}"
            )
    if report["mode"] == "execute":
        print(f"\nDeleted {report['deleted_count']} file(s), freed {report['deleted_human']}.")
    elif args.execute and not args.confirm_delete:
        print("\n[INFO] --execute ignored without --confirm-delete (stayed in dry-run).")
    else:
        print("\n[INFO] Dry-run only. No files were deleted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
