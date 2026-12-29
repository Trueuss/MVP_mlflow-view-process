"""Read-only audit of the template, including Git-ignored experiment files."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from experiment_manager.utils import configure_utf8_console

EMPTY_AREAS = {"data", "models", "runs", "mlflow_storage", "tracking", "demo_workspace"}
PLACEHOLDERS = {"data/README.md", "data/splits", "data/splits/.gitkeep",
                "models/README.md", "runs/.gitkeep", "mlflow_storage/.gitkeep"}
TOP = {".github", "configs", "docs", "examples", "experiment_manager", "scripts", "tests",
       "data", "models", "runs", "mlflow_storage"}
WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin", ".joblib",
           ".h5", ".hdf5", ".pkl", ".keras", ".gguf"}


def audit(root: Path) -> dict:
    issues = {}

    def flag(check: str, path: str) -> None:
        issues.setdefault(check, []).append(path)

    try:
        if not (root / ".git").exists():
            raise ValueError("No Git repository at workspace root")
        status = subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain", "-z", "-uall"],
            cwd=root, stderr=subprocess.PIPE
        )
        for entry in status.decode("utf-8", errors="replace").split("\0"):
            if entry:
                flag("git", entry)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        flag("git", str(exc))

    ledger = root / "experiments.jsonl"
    if not ledger.is_file() or ledger.stat().st_size:
        flag("ledger", ledger.name)
    try:
        registry = yaml.safe_load((root / "configs/models.yaml").read_text(encoding="utf-8"))
        if not isinstance(registry, dict) or registry.get("models") != {}:
            flag("registry", "configs/models.yaml")
    except (OSError, UnicodeError, yaml.YAMLError):
        flag("registry", "Missing or invalid configs/models.yaml")

    for required in TOP - {".github"}:
        if not (root / required).is_dir():
            flag("missing", required)

    def walk_error(exc: OSError) -> None:
        flag("unreadable", str(exc))

    for base, dirs, files in os.walk(root, onerror=walk_error):
        directory = Path(base)
        for name in sorted(dirs + files):
            item = directory / name
            rel = item.relative_to(root).as_posix()
            folder = name in dirs
            if rel == ".git" or (folder and name in {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}):
                if folder:
                    dirs.remove(name)
                continue
            area = rel.split("/")[0]
            if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
                flag("link", rel)
            elif area in EMPTY_AREAS and rel not in PLACEHOLDERS and (rel != area or area not in TOP):
                flag(area, rel)
            elif folder and directory == root and name not in TOP:
                flag("unexpected_directory", rel)
            elif (rel in {"configs/env.local.yaml", "configs/protocols", "experiments_amendments.jsonl"}
                  or name == ".env" or (name.startswith(".env.") and name != ".env.example")
                  or item.suffix.lower() in {".pem", ".key"}):
                flag("local", rel)
            elif item.suffix.lower() in WEIGHTS:
                flag("weights", rel)
            elif item.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
                flag("database", rel)
            else:
                continue
            if folder:
                dirs.remove(name)
    return {"ok": not issues, "workspace": str(root), "issues": issues}


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = audit(args.workspace.resolve())
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for check, errors in report["issues"].items():
            print(f"[FAIL] {check}: {', '.join(errors)}")
        print("Template status:", "CLEAN" if report["ok"] else "NOT CLEAN")
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
