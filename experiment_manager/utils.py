"""Shared utilities: paths, locking, atomic IO, provenance, sanitization, and metrics."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TRACKING_CONFIG: dict[str, Any] = {
    "project": {
        "name": "MyResearch",
        "experiment": "Default",
        "protocol_id": "protocol_v1",
    },
    "workspace": {
        "allowed_top_level_dirs": [
            "configs",
            "data",
            "models",
            "experiment_manager",
            "scripts",
            "runs",
            "mlflow_storage",
            "examples",
            "tests",
            "docs",
        ],
        "model_registry_mode": "strict",
        "require_model_under_models_dir": True,
    },
    "mlflow": {
        "enabled": True,
        "tracking_uri": "http://127.0.0.1:5000",
        "host": "127.0.0.1",
        "port": 5000,
        "connect_timeout_sec": 1.5,
        "request_timeout_sec": 10.0,
        "enable_system_metrics": True,
        "system_metrics_interval_sec": 10.0,
    },
    "verdict": {
        "min_delta": 0.0,
        "warn_on_test_primary_metric": True,
    },
    "artifacts": {
        "blocked_extensions": [
            ".pt",
            ".pth",
            ".ckpt",
            ".bin",
            ".safetensors",
            ".onnx",
            ".h5",
            ".pkl",
            ".joblib",
        ],
        "blocked_name_patterns": [
            ".env",
            "secret",
            "credential",
            "token",
            "password",
            "patient",
            "clinical",
            "private",
        ],
        "sensitive_param_keys": [
            "password",
            "secret",
            "token",
            "api_key",
            "apikey",
            "credential",
            "auth",
            "private_key",
        ],
        "max_artifact_size_mb": 25,
    },
    "checkpoint": {
        "dry_run_default": True,
        "allowed_dirs": ["runs", "checkpoints"],
        "allowed_extensions": [".pt", ".pth", ".ckpt", ".bin", ".safetensors"],
        "defer_pending_sync": True,
    },
}

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def configure_utf8_console() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows to avoid GBK encoding errors."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def discover_workspace(start: Path | None = None) -> Path:
    """Find the nearest project, without crossing into an unrelated Git checkout."""
    here = (start or Path.cwd()).resolve()
    env = os.environ.get("EXP_MANAGER_ROOT")
    selected = Path(env).expanduser().resolve() if env else None
    for folder in (here, *here.parents):
        if (folder / "configs/tracking.yaml").is_file():
            if selected and selected != folder:
                raise ValueError("EXP_MANAGER_ROOT conflicts with the current project. Use --workspace explicitly.")
            return folder
        if (folder / ".git").exists():
            break
    if selected and ((selected / "configs/tracking.yaml").is_file() or (selected / "experiments.jsonl").is_file()):
        return selected
    raise ValueError("No project found. Enter a research workspace or pass --workspace PATH.")


def resolve_workspace_root(workspace_root: str | Path | None = None) -> Path:
    """Explicit roots also support isolated, config-free legacy workspaces."""
    if workspace_root is not None:
        return Path(workspace_root).expanduser().resolve()
    try:
        return discover_workspace()
    except ValueError:
        if not os.environ.get("EXP_MANAGER_ROOT") and (PROJECT_ROOT / "scripts/doctor.py").is_file():
            return PROJECT_ROOT
        raise


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_tracking_config(
    workspace_root: str | Path | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load tracking YAML config merged recursively onto safe built-in defaults."""
    root = resolve_workspace_root(workspace_root)
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path).expanduser().resolve())
    else:
        candidates.append(root / "configs" / "tracking.yaml")

    loaded: dict[str, Any] = {}
    for candidate in candidates:
        if candidate.is_file():
            raw_text = candidate.read_text(encoding="utf-8")
            try:
                import yaml

                parsed = yaml.safe_load(raw_text)
                if isinstance(parsed, dict):
                    loaded = parsed
                    break
            except ImportError:
                # Gracefully fall back to defaults if PyYAML is unavailable.
                break
            except yaml.YAMLError as exc:
                raise ValueError(f"Invalid tracking configuration: {candidate}") from exc
            raise ValueError(f"Expected a tracking configuration mapping: {candidate}")
    return _deep_merge(DEFAULT_TRACKING_CONFIG, loaded)


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    key = str(lock_path.resolve()).lower() if os.name == "nt" else str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def workspace_lock(workspace_root: str | Path, timeout_sec: float = 30.0) -> Iterator[None]:
    """Serialize ledger writes across threads and processes via a dedicated lock file.

    Locks a dedicated file separately from the ledger so
    readers (agents, editors, dashboards) are never blocked on Windows.
    """
    root = resolve_workspace_root(workspace_root)
    from .layout import Layout
    lock_path = Layout(root).lock
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(lock_path)

    deadline = time.monotonic() + timeout_sec
    with tlock:
        # Ensure lock file has at least 1 byte so Windows byte-range lock is stable.
        with lock_path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()

            acquired = False
            if os.name == "nt":
                import msvcrt

                while True:
                    try:
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        acquired = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for workspace lock: {lock_path}"
                            )
                        time.sleep(0.01 + random.random() * 0.03)
                try:
                    yield
                finally:
                    if acquired:
                        try:
                            handle.seek(0)
                            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        acquired = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for workspace lock: {lock_path}"
                            )
                        time.sleep(0.01 + random.random() * 0.03)
                try:
                    yield
                finally:
                    if acquired:
                        try:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                        except OSError:
                            pass


def atomic_write_text(path: str | Path, content: str) -> Path:
    """Write UTF-8 text atomically using temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        last_err: OSError | None = None
        for attempt in range(8):
            try:
                os.replace(tmp_path, target)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Serialize data as UTF-8 JSON atomically (NaN/Inf disallowed)."""
    content = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    return atomic_write_text(path, content)


def append_jsonl(path: str | Path, obj: Mapping[str, Any]) -> None:
    """Append one UTF-8 JSON line durably (caller should hold workspace_lock)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
    with target.open("a+b") as fh:
        fh.seek(0, os.SEEK_END)
        if fh.tell() > 0:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
        fh.write(encoded + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file; returns [] if missing."""
    target = Path(path)
    if not target.is_file():
        return []
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {target}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object at {target}:{line_no}")
            records.append(obj)
    return records


def now_iso() -> str:
    """Local ISO-8601 timestamp with timezone offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def now_ms() -> int:
    """Current epoch timestamp in milliseconds."""
    return int(time.time() * 1000)


def generate_run_uid() -> str:
    """Generate a unique, filesystem-safe run UID."""
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def to_workspace_relative_path(
    path: str | Path | None,
    workspace_root: str | Path,
) -> str:
    """Convert path to POSIX relative path when strictly inside workspace_root."""
    if not path:
        return ""
    root = resolve_workspace_root(workspace_root)
    raw = Path(path)
    candidate = (raw if raw.is_absolute() else (root / raw))
    try:
        resolved = candidate.resolve()
    except OSError:
        resolved = candidate
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return resolved.as_posix()


def check_path_safety(
    target: str | Path,
    workspace_root: str | Path,
) -> tuple[bool, str, Path | None]:
    """Verify target is strictly inside workspace_root with zero symlink traversal.

    Checks both the target itself and every intermediate path component relative
    to workspace_root.
    """
    if not target:
        return False, "empty_path", None

    root = resolve_workspace_root(workspace_root)
    raw_path = Path(target)
    candidate = raw_path if raw_path.is_absolute() else (root / raw_path)

    # Check symlink status on candidate itself (even before resolving).
    if candidate.is_symlink():
        return False, "blocked_symlink", candidate

    # Walk intermediate components inside root when candidate appears lexically inside root.
    try:
        rel_lexical = candidate.relative_to(root)
    except ValueError:
        rel_lexical = None

    if rel_lexical is not None:
        cur = root
        for part in rel_lexical.parts:
            cur = cur / part
            if cur.is_symlink():
                return False, "blocked_symlink", cur

    # Also check lexical parents if target was given relative to workspace.
    if not raw_path.is_absolute():
        cur = root
        for part in raw_path.parts:
            cur = cur / part
            if cur.is_symlink():
                return False, "blocked_symlink", cur

    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return False, f"unresolvable_path:{exc}", None

    try:
        resolved.relative_to(root)
    except ValueError:
        return False, "blocked_outside_workspace", resolved

    return True, "ok", resolved


def get_git_info(cwd: str | Path) -> dict[str, Any]:
    """Read git short commit and dirty state; gracefully returns no-git if absent."""
    workdir = Path(cwd)
    def _git(*args: str) -> str:
        return (
            subprocess.check_output(
                ["git", *args],
                cwd=str(workdir),
                timeout=10,
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8", errors="replace")
            .strip()
        )

    try:
        commit = _git("rev-parse", "--short", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
        return {
            "git_commit": f"{commit}*" if dirty else commit,
            "git_dirty": dirty,
            "git_available": True,
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "git_commit": "no-git",
            "git_dirty": False,
            "git_available": False,
        }


def compute_code_digest(
    target_paths: Sequence[str | Path] | None = None,
    workspace_root: str | Path | None = None,
    *,
    max_files: int = 200,
) -> str:
    """Compute a deterministic SHA-256 short digest (16 hex) over key Python sources."""
    root = resolve_workspace_root(workspace_root)
    files: list[Path] = []
    if target_paths:
        for p in target_paths:
            path = Path(p)
            if path.is_file():
                files.append(path.resolve())
            elif path.is_dir():
                files.extend(sorted(f.resolve() for f in path.rglob("*.py") if f.is_file()))
    else:
        skip_dirs = {"__pycache__", ".git", ".research", ".venv", "runs", "mlflow_storage", "demo_workspace", ".pytest_cache"}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
            for fname in sorted(filenames):
                if fname.endswith(".py"):
                    files.append((Path(dirpath) / fname).resolve())
                    if len(files) >= max_files:
                        break
            if len(files) >= max_files:
                break

    if not files:
        return "none"

    hasher = hashlib.sha256()
    seen: set[Path] = set()
    for path in sorted(files):
        if path in seen:
            continue
        seen.add(path)
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.name
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        try:
            hasher.update(path.read_bytes())
        except OSError:
            continue
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


def compute_split_digest(
    train_ids: Sequence[Any],
    val_ids: Sequence[Any],
    test_ids: Sequence[Any] | None = None,
) -> str:
    """Compute full SHA-256 short digest over ALL indices in train/val/test splits.

    Never truncates to the first N items; sorting guarantees stability against
    list reordering within a split.
    """
    payload = {
        "train": sorted(str(x) for x in train_ids),
        "val": sorted(str(x) for x in val_ids),
        "test": sorted(str(x) for x in test_ids) if test_ids is not None else [],
    }
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def collect_environment_info() -> dict[str, Any]:
    """Collect safe runtime metadata without reading any environment credentials."""
    packages: dict[str, str | None] = {}
    for pkg in ("torch", "numpy", "mlflow", "PyYAML", "psutil", "requests"):
        try:
            packages[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            packages[pkg] = None
        except Exception:
            packages[pkg] = None

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cwd": str(Path.cwd()),
        "packages": packages,
    }


def _is_sensitive_key(key: str, sensitive_keys: Sequence[str]) -> bool:
    lowered = key.lower()
    return any(tok.lower() in lowered for tok in sensitive_keys)


def sanitize_dict(
    data: Mapping[str, Any] | None,
    sensitive_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Recursively redact sensitive keys and coerce non-JSON-safe scalars."""
    if not data:
        return {}
    patterns = list(
        sensitive_keys
        if sensitive_keys is not None
        else DEFAULT_TRACKING_CONFIG["artifacts"]["sensitive_param_keys"]
    )

    def _clean(value: Any, key_name: str = "") -> Any:
        if key_name and _is_sensitive_key(key_name, patterns):
            return "***REDACTED***"
        if isinstance(value, Mapping):
            return {str(k): _clean(v, str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_clean(v) for v in value]
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, float):
            if not math.isfinite(value):
                return str(value)
            return value
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        return str(value)

    return _clean(dict(data))


def flatten_params(
    data: Mapping[str, Any] | None,
    *,
    prefix: str = "",
    max_len: int = 500,
    sensitive_keys: Sequence[str] | None = None,
) -> dict[str, str]:
    """Flatten nested parameter dicts into MLflow-safe string key/value pairs."""
    sanitized = sanitize_dict(data, sensitive_keys=sensitive_keys)
    out: dict[str, str] = {}

    def _walk(obj: Any, cur_key: str) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                next_key = f"{cur_key}.{k}" if cur_key else str(k)
                _walk(v, next_key)
        elif isinstance(obj, (list, tuple)):
            encoded = json.dumps(obj, ensure_ascii=False)
            out[cur_key] = encoded[:max_len]
        elif obj is not None:
            out[cur_key] = str(obj)[:max_len]

    _walk(sanitized, prefix)
    return out


def is_safe_artifact(path: str | Path, config: Mapping[str, Any] | None = None) -> tuple[bool, str]:
    """Reject weights, sensitive files, directories, and oversized files before MLflow upload."""
    p = Path(path)
    if not p.exists():
        return False, "missing"
    if not p.is_file():
        return False, "not_a_file"

    art_cfg = (config or DEFAULT_TRACKING_CONFIG).get("artifacts", {})
    blocked_exts = {e.lower() for e in art_cfg.get("blocked_extensions", DEFAULT_TRACKING_CONFIG["artifacts"]["blocked_extensions"])}
    blocked_patterns = [pat.lower() for pat in art_cfg.get("blocked_name_patterns", DEFAULT_TRACKING_CONFIG["artifacts"]["blocked_name_patterns"])]
    max_mb = float(art_cfg.get("max_artifact_size_mb", 25))

    if p.suffix.lower() in blocked_exts:
        return False, f"blocked_extension:{p.suffix}"

    lowered_name = p.name.lower()
    for pat in blocked_patterns:
        if pat in lowered_name:
            return False, f"blocked_pattern:{pat}"

    size_bytes = p.stat().st_size
    if size_bytes > max_mb * 1024 * 1024:
        return False, f"exceeds_max_size_mb:{size_bytes}"

    return True, "ok"


def is_finite_number(val: Any) -> bool:
    """Return True iff val is a real finite number (excluding bool)."""
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def sanitize_metrics(
    metrics: Mapping[str, Any] | None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Separate valid finite float metrics from NaN/Inf/non-numeric entries."""
    valid: dict[str, float] = {}
    invalid: dict[str, str] = {}
    if not metrics:
        return valid, invalid

    for key, value in metrics.items():
        if is_finite_number(value):
            valid[str(key)] = float(value)
        else:
            invalid[str(key)] = repr(value)
    return valid, invalid


def sample_system_metrics() -> dict[str, float]:
    """Collect optional lightweight CPU/RAM/CUDA metrics when supported."""
    metrics: dict[str, float] = {}
    try:
        import psutil

        metrics["system/cpu_utilization_percentage"] = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        metrics["system/memory_used_mb"] = round(vm.used / (1024 * 1024), 2)
        metrics["system/memory_utilization_percentage"] = float(vm.percent)
    except Exception:
        pass

    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            metrics["system/gpu_memory_allocated_mb"] = round(
                torch_mod.cuda.memory_allocated() / (1024 * 1024), 2
            )
            metrics["system/gpu_memory_max_allocated_mb"] = round(
                torch_mod.cuda.max_memory_allocated() / (1024 * 1024), 2
            )
    except Exception:
        pass

    return metrics


def format_bytes(num_bytes: int) -> str:
    """Format byte size into human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def parse_exp_id(exp_id: str | None) -> int:
    """Extract numeric portion of `exp_NNN`; returns 0 if unparseable."""
    if not exp_id:
        return 0
    if exp_id.startswith("exp_"):
        suffix = exp_id[4:]
        if suffix.isdigit():
            return int(suffix)
    return 0


def format_exp_id(number: int) -> str:
    """Format experiment sequence number into canonical `exp_001` form."""
    return f"exp_{number:03d}"
