"""Compatibility entrypoint for rebuild_dashboard."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_manager.commands.rebuild_dashboard import main

if __name__ == "__main__":
    raise SystemExit(main())
