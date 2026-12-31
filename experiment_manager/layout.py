"""Local state locations shared by the CLI and the Python API."""
from pathlib import Path

from .utils import load_tracking_config
from .versions import check_formats


class Layout:
    def __init__(self, root: Path):
        self.root = root
        cfg = load_tracking_config(root)
        check_formats(cfg)
        mode = cfg["workspace"].get("layout", "legacy")
        if mode not in ("compact", "legacy"):
            raise ValueError(f"Unknown workspace layout: {mode}")
        self.compact = mode == "compact"
        state = root / ".research"
        if self.compact:
            if cfg.get("evaluation_required") is not True:
                raise ValueError("Compact projects require evaluation_required: true")
            if (root / "experiments.jsonl").exists():
                raise ValueError("Unexpected legacy ledger in compact workspace. Check configs/tracking.yaml.")
        elif state.exists():
            raise ValueError("Found .research without compact layout. Check configs/tracking.yaml.")

        base = state if self.compact else root
        self.ledger = base / "experiments.jsonl"
        self.amendments = base / ("amendments.jsonl" if self.compact else "experiments_amendments.jsonl")
        self.sync = base / ("sync_state.json" if self.compact else "tracking/sync_state.json")
        self.lock = base / ".exp_manager.lock"
        self.mlflow = base / ("mlflow" if self.compact else "mlflow_storage")
        self.graph = root / ("EXPERIMENT_GRAPH.md" if self.compact else "EXPERIMENT_TREE.md")
        if self.compact:
            for path in (state, self.ledger, self.amendments, self.sync, self.lock, self.mlflow,
                         self.mlflow / "artifacts", self.mlflow / "mlflow.db"):
                if path.resolve() != path or path.is_symlink():
                    raise ValueError(f"Linked research storage is not allowed: {path}")
