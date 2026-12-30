"""Load the manager in the model's Python without adding an entire second site-packages."""
import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    # Preload only the tracking API. Resolve model dependencies in the training env.
    sys.path[0] = str(Path(__file__).resolve().parents[2])
    import exp_logger  # noqa: F401

    sys.argv.pop(0)
    sys.path[0] = str(Path(sys.argv[0]).parent)
    runpy.run_path(sys.argv[0], run_name="__main__")
