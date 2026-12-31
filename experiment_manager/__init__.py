"""Lightweight, local-first MLflow experiment manager for AI Agent research workflows."""

from .checkpoint_manager import CheckpointManager
from .leaderboard import render_leaderboard, write_leaderboard
from .lineage import analyze_lineage, render_experiment_tree, write_experiment_tree
from .mlflow_backend import MLflowBackend
from .query import ExperimentQuery
from .registry import ExperimentRegistry, build_comparability_profile
from .tracker import (
    ExperimentTracker,
    add_log_args,
    amend_experiment,
    log_experiment,
    log_multiseed_summary,
    rebuild_dashboards,
)
from .utils import (
    PROJECT_ROOT,
    compute_code_digest,
    compute_split_digest,
    load_tracking_config,
    resolve_workspace_root,
)
from .workspace import (
    check_workspace_structure,
    find_mlflow_command,
    load_local_envs,
    load_models_registry,
    resolve_env_python,
    resolve_model_spec,
)

from .versions import FRAMEWORK_VERSION as __version__

__all__ = [
    "__version__",
    "PROJECT_ROOT",
    "CheckpointManager",
    "ExperimentQuery",
    "ExperimentRegistry",
    "ExperimentTracker",
    "MLflowBackend",
    "add_log_args",
    "amend_experiment",
    "analyze_lineage",
    "build_comparability_profile",
    "check_workspace_structure",
    "compute_code_digest",
    "compute_split_digest",
    "find_mlflow_command",
    "load_local_envs",
    "load_models_registry",
    "load_tracking_config",
    "log_experiment",
    "log_multiseed_summary",
    "rebuild_dashboards",
    "render_experiment_tree",
    "render_leaderboard",
    "resolve_env_python",
    "resolve_model_spec",
    "resolve_workspace_root",
    "write_experiment_tree",
    "write_leaderboard",
]
