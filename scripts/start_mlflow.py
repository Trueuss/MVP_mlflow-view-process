"""Compatibility entrypoint for start_mlflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_manager.commands.start_mlflow import main

if __name__ == "__main__":
    raise SystemExit(main())
