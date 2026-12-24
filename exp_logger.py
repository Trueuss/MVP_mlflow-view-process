"""Root entrypoint re-exporting unified experiment tracking and workspace helpers.

Running `python exp_logger.py` directly rebuilds LEADERBOARD.md and EXPERIMENT_TREE.md
from the local append-only `experiments.jsonl` ledger.
"""

from experiment_manager.tracker import (
    ExperimentTracker,
    _main,
    add_log_args,
    amend_experiment,
    log_experiment,
    log_multiseed_summary,
    rebuild_dashboards,
)
from experiment_manager.utils import compute_split_digest
from experiment_manager.workspace import (
    check_workspace_structure,
    find_mlflow_command,
    load_models_registry,
)

__all__ = [
    "ExperimentTracker",
    "add_log_args",
    "amend_experiment",
    "check_workspace_structure",
    "compute_split_digest",
    "find_mlflow_command",
    "load_models_registry",
    "log_experiment",
    "log_multiseed_summary",
    "rebuild_dashboards",
]

if __name__ == "__main__":
    raise SystemExit(_main())
