"""Fixed workspace directory contract, multi-model registry, and portable env discovery."""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping

from .utils import check_path_safety, load_tracking_config, resolve_workspace_root

IGNORED_TOP_DIRS = frozenset(
    {
        ".git",
        ".github",
        ".pytest_cache",
        "__pycache__",
        ".venv",
        "venv",
        ".vscode",
        ".idea",
        "build",
        "dist",
    }
)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return dict(data) if isinstance(data, Mapping) else {}
    except Exception:
        return {}


def load_models_registry(workspace_root: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load `configs/models.yaml` (`models` mapping). Returns {} if missing or empty."""
    root = resolve_workspace_root(workspace_root)
    raw = _load_yaml_dict(root / "configs" / "models.yaml")
    models = raw.get("models")
    if not isinstance(models, Mapping):
        return {}
    return {str(k): dict(v) for k, v in models.items() if isinstance(v, Mapping)}


def load_local_envs(workspace_root: str | Path | None = None) -> dict[str, str]:
    """Load `configs/env.local.yaml` (`envs` mapping). Returns {} if missing."""
    root = resolve_workspace_root(workspace_root)
    raw = _load_yaml_dict(root / "configs" / "env.local.yaml")
    envs = raw.get("envs")
    if not isinstance(envs, Mapping):
        return {}
    return {str(k): str(v).strip() for k, v in envs.items() if v is not None and str(v).strip()}


def _discover_conda_bases() -> list[Path]:
    """Infer conda installation roots dynamically without hardcoded machine paths."""
    bases: list[Path] = []
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        p = Path(conda_exe).resolve()
        # <base>/Scripts/conda.exe or <base>/bin/conda or <base>/condabin/conda.bat
        if p.parent.name.lower() in {"scripts", "bin", "condabin"}:
            bases.append(p.parent.parent)

    exe = Path(sys.executable).resolve()
    # If running inside <base>/envs/<name>/(python.exe|bin/python)
    for parent in exe.parents:
        if parent.name.lower() == "envs" and parent.parent.is_dir():
            bases.append(parent.parent)
        if (parent / "envs").is_dir():
            bases.append(parent)
            break

    unique: list[Path] = []
    seen: set[Path] = set()
    for b in bases:
        if b not in seen:
            seen.add(b)
            unique.append(b)
    return unique


def resolve_env_python(
    env_name: str | None,
    workspace_root: str | Path | None = None,
) -> str:
    """Resolve a logical environment name to an executable Python interpreter path."""
    # Keep the venv interpreter symlink. Resolving it can select the base environment.
    if not env_name or env_name.lower() in {"current", "self"}:
        return sys.executable

    local_envs = load_local_envs(workspace_root)
    if env_name in local_envs:
        mapped = local_envs[env_name]
        if mapped.lower() in {"current", "self"}:
            return sys.executable
        candidate = Path(mapped).expanduser()
        if candidate.is_file():
            return str(candidate.absolute())
        raise FileNotFoundError(
            f"Local env '{env_name}' in configs/env.local.yaml points to missing executable: {mapped}"
        )

    if env_name.lower() == "default":
        return sys.executable

    env_var = f"EXP_ENV_{env_name.upper().replace('-', '_')}"
    if os.environ.get(env_var):
        candidate = Path(os.environ[env_var]).expanduser()
        if candidate.is_file():
            return str(candidate.absolute())
        raise FileNotFoundError(f"{env_var} points to missing executable: {candidate}")

    # Dynamic conda sibling lookup (portable across OS & installation drive)
    for base in _discover_conda_bases():
        for rel in ("python.exe", "bin/python", "bin/python3"):
            cand = base / "envs" / env_name / rel
            if cand.is_file():
                return str(cand.absolute())

    # Allow passing a direct existing path as env_name
    direct = Path(env_name).expanduser()
    if direct.is_file():
        return str(direct.absolute())

    raise FileNotFoundError(
        f"Cannot resolve environment '{env_name}'. "
        "Map it in configs/env.local.yaml (copied from configs/env.local.yaml.example)."
    )


def find_mlflow_command(
    workspace_root: str | Path | None = None,
    explicit_exe: str | None = None,
) -> list[str] | None:
    """Portably locate an MLflow CLI command without hardcoded absolute paths."""
    if explicit_exe:
        p = Path(explicit_exe).expanduser()
        if p.is_file():
            name = p.name.lower()
            if name.startswith("mlflow"):
                return [str(p.absolute())]
            return [str(p.absolute()), "-m", "mlflow"]

    env_exe = os.environ.get("MLFLOW_EXE")
    if env_exe:
        p = Path(env_exe).expanduser()
        if p.is_file():
            return [str(p.absolute())]

    local_envs = load_local_envs(workspace_root)
    mapped = local_envs.get("mlflow_server")
    if mapped:
        p = Path(mapped).expanduser()
        if p.is_file():
            if p.name.lower().startswith("mlflow"):
                return [str(p.absolute())]
            return [str(p.absolute()), "-m", "mlflow"]

    which_mlflow = shutil.which("mlflow")
    if which_mlflow:
        return [which_mlflow]

    if importlib.util.find_spec("mlflow") is not None:
        return [sys.executable, "-m", "mlflow"]

    # Dynamic sibling conda env named `mlflow-server` (zero hardcoded drive letters)
    for base in _discover_conda_bases():
        for rel in ("Scripts/mlflow.exe", "bin/mlflow"):
            cand = base / "envs" / "mlflow-server" / rel
            if cand.is_file():
                return [str(cand.absolute())]

    return None


def validate_model_registration(
    model_name: str,
    workspace_root: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Enforce `configs/models.yaml` registration when models are declared."""
    root = resolve_workspace_root(workspace_root)
    cfg = dict(config) if config is not None else load_tracking_config(root)
    ws_cfg = cfg.get("workspace", {})
    mode = str(ws_cfg.get("model_registry_mode") or "strict").lower()
    if mode == "off":
        return True, "registry_disabled"

    models = load_models_registry(root)
    if not models:
        return True, "registry_empty"

    if model_name in models:
        return True, "registered"

    msg = (
        f"Model '{model_name}' is not registered in configs/models.yaml. "
        f"Registered models: {', '.join(sorted(models))}. "
        "Keep each model in a single directory under models/<model_id>/ and register it in configs/models.yaml."
    )
    if mode == "strict":
        raise ValueError(msg)
    print(f"[WARN] {msg}", file=sys.stderr)
    return False, "unregistered_warn"


def resolve_model_spec(
    model_id: str,
    workspace_root: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve and validate a registered model spec and its Python environment."""
    root = resolve_workspace_root(workspace_root)
    cfg = dict(config) if config is not None else load_tracking_config(root)
    models = load_models_registry(root)
    if model_id not in models:
        available = ", ".join(sorted(models)) if models else "(none registered yet)"
        raise ValueError(
            f"Model '{model_id}' not found in configs/models.yaml. Available: {available}"
        )

    spec = dict(models[model_id])
    code_dir_raw = str(spec.get("code_dir") or f"models/{model_id}")
    entrypoint_raw = str(spec.get("entrypoint") or "")
    if not entrypoint_raw:
        raise ValueError(f"Model '{model_id}' in configs/models.yaml is missing 'entrypoint'.")

    require_under_models = bool(cfg.get("workspace", {}).get("require_model_under_models_dir", True))
    safe_dir, dir_reason, code_dir = check_path_safety(code_dir_raw, root)
    if not safe_dir or code_dir is None:
        raise ValueError(f"Model '{model_id}' code_dir rejected ({dir_reason}): {code_dir_raw}")
    if cfg.get("workspace", {}).get("layout") == "compact":
        if code_dir != root / "models" / model_id or code_dir.parent != root / "models":
            raise ValueError(f"Model '{model_id}' must use models/{model_id}/")
    if require_under_models:
        rel_dir = code_dir.relative_to(root).as_posix()
        if not rel_dir.startswith("models/"):
            raise ValueError(
                f"Model '{model_id}' code_dir must live under models/, got: {rel_dir}"
            )

    safe_ep, ep_reason, entrypoint = check_path_safety(entrypoint_raw, root)
    if not safe_ep or entrypoint is None:
        raise ValueError(f"Model '{model_id}' entrypoint rejected ({ep_reason}): {entrypoint_raw}")
    if not entrypoint.is_file():
        raise FileNotFoundError(f"Model '{model_id}' entrypoint does not exist: {entrypoint}")
    try:
        entrypoint.relative_to(code_dir)
    except ValueError as exc:
        raise ValueError(
            f"Model '{model_id}' entrypoint ({entrypoint_raw}) must reside inside code_dir ({code_dir_raw})."
        ) from exc

    env_name = str(spec.get("env") or "default")
    python_exe = resolve_env_python(env_name, root)

    return {
        "model_id": model_id,
        "code_dir": code_dir,
        "code_dir_rel": code_dir.relative_to(root).as_posix(),
        "entrypoint": entrypoint,
        "entrypoint_rel": entrypoint.relative_to(root).as_posix(),
        "env": env_name,
        "python_exe": python_exe,
        "role": str(spec.get("role") or "proposed"),
        "modifiable": bool(spec.get("modifiable", True)),
        "description": str(spec.get("description") or ""),
    }


def check_workspace_structure(
    workspace_root: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit fixed top-level folder whitelist, models/ registry parity, and local envs."""
    root = resolve_workspace_root(workspace_root)
    cfg = dict(config) if config is not None else load_tracking_config(root)
    ws_cfg = cfg.get("workspace", {})
    allowed = {str(d).strip("/\\") for d in ws_cfg.get("allowed_top_level_dirs", [])}
    compact = ws_cfg.get("layout") == "compact"
    if compact:
        allowed = {"configs", "data", "models", "runs", ".research"}
    else:
        allowed |= {"configs", "data", "models", "experiment_manager", "scripts", "runs", "mlflow_storage", "examples", "tests", "docs"}
    missing_dirs = sorted(d for d in ("configs", "data", "models", "runs") if compact and not (root / d).is_dir())

    unauthorized_top_dirs: list[str] = []
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            name = entry.name
            if name in allowed or name in IGNORED_TOP_DIRS or name.endswith(".egg-info"):
                continue
            # Also ignore hidden tool folders? Keep strict except explicitly known ignored ones.
            unauthorized_top_dirs.append(name)

    models = load_models_registry(root)
    registered_dirs: set[str] = set()
    missing_registered_paths: list[dict[str, str]] = []
    for mid, spec in models.items():
        code_dir_raw = str(spec.get("code_dir") or f"models/{mid}").replace("\\", "/").strip("/")
        registered_dirs.add(code_dir_raw)
        ep_raw = str(spec.get("entrypoint") or "").replace("\\", "/").strip("/")
        if not (root / code_dir_raw).is_dir():
            missing_registered_paths.append({"model_id": mid, "kind": "code_dir", "path": code_dir_raw})
        if not ep_raw or not (root / ep_raw).is_file():
            missing_registered_paths.append({"model_id": mid, "kind": "entrypoint", "path": ep_raw})

    ghost_model_dirs: list[str] = []
    models_root = root / "models"
    if models_root.is_dir():
        for entry in sorted(models_root.iterdir()):
            if not entry.is_dir() or entry.name in {"__pycache__", ".pytest_cache"}:
                continue
            rel = f"models/{entry.name}"
            if rel not in registered_dirs:
                ghost_model_dirs.append(rel)

    local_envs = load_local_envs(root)
    invalid_local_envs: list[dict[str, str]] = []
    for ename, epath in local_envs.items():
        if epath.lower() in {"current", "self"}:
            continue
        if not Path(epath).expanduser().is_file():
            invalid_local_envs.append({"env": ename, "path": epath})

    ok = (
        not unauthorized_top_dirs
        and not missing_dirs
        and not ghost_model_dirs
        and not missing_registered_paths
        and not invalid_local_envs
    )
    return {
        "ok": ok,
        "missing_directories": missing_dirs,
        "unauthorized_top_dirs": unauthorized_top_dirs,
        "ghost_model_dirs": ghost_model_dirs,
        "missing_registered_paths": missing_registered_paths,
        "invalid_local_envs": invalid_local_envs,
        "registered_models": sorted(models.keys()),
        "local_envs": sorted(local_envs.keys()),
        "allowed_top_level_dirs": sorted(allowed),
    }
