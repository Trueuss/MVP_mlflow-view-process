"""Compatibility entrypoint for doctor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_manager.commands.doctor import main, run_doctor

if __name__ == "__main__":
    raise SystemExit(main())
