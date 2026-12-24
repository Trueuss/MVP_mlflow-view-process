"""Rebuild LEADERBOARD.md and EXPERIMENT_TREE.md from local experiments.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import configure_utf8_console


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Rebuild Markdown leaderboard and experiment lineage tree.")
    parser.add_argument("--workspace", default=None, help="Workspace directory (defaults to project root).")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow Tracking URI for run links.")
    args = parser.parse_args()
    lb_path, tree_path = rebuild_dashboards(args.workspace, tracking_uri=args.tracking_uri)
    print(f"LEADERBOARD rebuilt: {lb_path}")
    print(f"EXPERIMENT_TREE rebuilt: {tree_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
