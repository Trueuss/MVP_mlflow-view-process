"""Rebuild LEADERBOARD.md and EXPERIMENT_TREE.md from local experiments.jsonl."""

from __future__ import annotations

import argparse

from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import configure_utf8_console


def main(argv=None) -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Rebuild Markdown leaderboard and experiment lineage tree.")
    parser.add_argument("--workspace", default=None, help="Workspace directory (defaults to project root).")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow Tracking URI for run links.")
    args = parser.parse_args(argv)
    lb_path, tree_path = rebuild_dashboards(args.workspace, tracking_uri=args.tracking_uri)
    for path in (lb_path, tree_path):
        print(f"Rebuilt {path}" if path.is_file() else f"Skipped {path.name} (no data yet)")
    return 0
