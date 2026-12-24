"""CLI tool for AI Agents and researchers to query experiment history."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.query import run_query_cli

if __name__ == "__main__":
    raise SystemExit(run_query_cli())
