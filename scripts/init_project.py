"""Create an independent research workspace from this template."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import configure_utf8_console
from scripts.doctor import run_doctor


def choose_port(requested: int | None) -> int:
    ports = [requested] if requested is not None else range(5001, 5101)
    for port in ports:
        if not 1 <= port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise ValueError("No available port. Try another --port")


def copy_template(dest: Path) -> None:
    # Include only framework sources in Git and the fixed template files.
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "scripts/*.py", "scripts/*.ps1",
         "experiment_manager/*.py", "examples/*.py", "tests/*.py", "docs/*.md",
         ".github/workflows/ci.yml"], cwd=ROOT
    ).decode("utf-8").split("\0")
    files = set(filter(None, paths)) | {
        ".gitignore", "AGENTS.md", "CLAUDE.md", "LICENSE", "README.md", "CHANGELOG.md",
        "README.en.md", "requirements.txt", "pyproject.toml", "exp_logger.py",
        "scripts/init_project.py", "scripts/check_clean.py",
        "experiment_manager/module_graph.py", "examples/demo_module_graph.py",
        "experiment_manager/evaluation_protocol.py", "experiment_manager/evaluator.py",
        "scripts/evaluation.py", "configs/evaluation.example.yaml",
        "examples/demo_evaluation.py", "docs/evaluation.md",
        "configs/env.local.yaml.example", "configs/experiments/example_experiment.yaml",
        "models/README.md", "data/README.md", "data/splits/.gitkeep",
        "runs/.gitkeep", "mlflow_storage/.gitkeep",
    }
    if not {"scripts/doctor.py", "scripts/run_model.py", "experiment_manager/tracker.py"} <= files:
        raise ValueError("Expected a Git checkout with tracked framework sources")
    for rel in sorted(files):
        source = ROOT / rel
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Missing or linked template file: {rel}")
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest / rel)


def initialize(parent: Path, name: str, requested: int | None) -> Path:
    if not re.fullmatch(r"[\w-][\w. -]*", name) or name.endswith((" ", ".")):
        raise ValueError("Use a single project name without path separators")
    dest = parent.expanduser().resolve() / name
    if dest == ROOT or ROOT in dest.parents:
        raise ValueError("Choose a destination outside the template")
    if any(key in os.environ for key in
           ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")):
        raise ValueError("Unset Git directory/index overrides before initialization")
    port = choose_port(requested)
    tracking = ROOT / "configs/tracking.yaml"
    if tracking.resolve() != tracking:
        raise ValueError("Refusing linked tracking configuration")
    cfg = yaml.safe_load(tracking.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not all(isinstance(cfg.get(k), dict) for k in ("project", "mlflow")):
        raise ValueError("Invalid template tracking configuration")
    cfg["project"]["name"] = name
    cfg["mlflow"].update(host="127.0.0.1", port=port, tracking_uri=f"http://127.0.0.1:{port}")
    dest.mkdir(parents=True, exist_ok=False)
    try:
        copy_template(dest)
        configs = dest / "configs"
        (configs / "tracking.yaml").write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        (configs / "models.yaml").write_text("models: {}\n", encoding="utf-8")
        shutil.copyfile(configs / "env.local.yaml.example", configs / "env.local.yaml")
        (dest / "experiments.jsonl").touch()
        rebuild_dashboards(dest)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=dest, check=True)
        report = run_doctor(dest)
        if not report["ok"] or report["ledger"]["raw_records"]:
            raise ValueError(f"Workspace self-check failed: {report['structure']}")
    except BaseException:
        # mkdir succeeded exclusively, never remove a pre-existing project.
        shutil.rmtree(dest)
        raise
    print(f"Created {dest} (doctor OK, 0 experiments, independent Git main)")
    print(f"MLflow configured at {cfg['mlflow']['tracking_uri']} (server not started)")
    return dest


def main() -> None:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--path", required=True, type=Path, help="Parent directory")
    parser.add_argument("--port", type=int, help="Default: first free port in 5001-5100")
    args = parser.parse_args()
    try:
        initialize(args.path, args.name, args.port)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
