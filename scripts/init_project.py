"""Create an independent research workspace from this template."""
from __future__ import annotations

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from experiment_manager import __version__
from experiment_manager.versions import FORMATS
from experiment_manager.tracker import rebuild_dashboards
from experiment_manager.utils import configure_utf8_console
from scripts.doctor import run_doctor

# Only public runtime files can enter the wheel. Never package a working tree,
# a task-specific evaluator, a researcher's models or machine-local config.
ENGINE = {
    "experiment_manager/" + name + ".py" for name in (
        "__init__", "__main__", "cli", "layout", "checkpoint_manager", "evaluation_protocol",
        "versions", "evaluation_rules", "compatibility", "commands/maintenance",
        "evaluator", "leaderboard", "lineage", "mlflow_backend", "module_graph", "query",
        "registry", "tracker", "utils", "workspace", "commands/__init__", "commands/doctor",
        "commands/evaluation", "commands/run_model", "commands/training_entry",
        "commands/clean_checkpoints", "commands/rebuild_dashboard", "commands/start_mlflow",
        "commands/sync_mlflow",
    )
} | {"experiment_manager/agent_guide.md"}
USER_FILES = {"docs/template/" + name for name in ("AGENTS.md", "README.md", "gitignore")}


def source_file(rel: str) -> Path:
    source = ROOT / rel
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"Missing or linked template file: {rel}")
    return source


def build_wheel(destination: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="research-build-") as temp:
        stage = Path(temp)
        for rel in ENGINE | {"exp_logger.py", "pyproject.toml", "LICENSE"}:
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file(rel), stage / rel)
        shutil.copyfile(source_file("docs/template/README.md"), stage / "README.md")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
             "--no-build-isolation", "--no-cache-dir", "--wheel-dir", str(destination), "."],
            cwd=stage, capture_output=True, text=True, errors="replace",
        )
        if result.returncode:
            raise ValueError("Wheel build failed. Install setuptools>=64 and wheel in the build environment.\n"
                             + result.stderr[-1500:])
    wheel, = destination.glob(f"ai_research_exp_manager-{__version__}-*.whl")
    return wheel


def compact_template(dest: Path, name: str, port: int) -> None:
    configs = dest / "configs"
    (configs / "experiments").mkdir(parents=True)
    for directory in ("data", "models", "runs"):
        (dest / directory).mkdir()
        (dest / directory / ".gitkeep").touch()
    for rel in USER_FILES:
        filename = Path(rel).name
        shutil.copyfile(source_file(rel), dest / (".gitignore" if filename == "gitignore" else filename))
    for filename in ("evaluation.example.yaml", "env.local.yaml.example", "experiments/example_experiment.yaml"):
        shutil.copyfile(source_file("configs/" + filename), configs / filename)
    experiment = configs / "experiments/example_experiment.yaml"
    example = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    example["project"] = name
    example["notes"] = "Use research run --model my_model --config configs/experiments/<name>.yaml"
    experiment.write_text(yaml.safe_dump(example, allow_unicode=True, sort_keys=False), encoding="utf-8")
    evaluation = configs / "evaluation.example.yaml"
    evaluation.write_text(evaluation.read_text(encoding="utf-8").replace("scripts/evaluation.py", "research eval"),
                          encoding="utf-8")
    cfg = {
        **FORMATS, "created_with": __version__,
        "project": {"name": name},
        "workspace": {"layout": "compact", "model_registry_mode": "strict"},
        "evaluation_required": True,
        "mlflow": {"host": "127.0.0.1", "port": port, "tracking_uri": f"http://127.0.0.1:{port}"},
    }
    (configs / "tracking.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (configs / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    wheel = build_wheel(configs)
    (dest / "requirements.txt").write_text(f"./configs/{wheel.name}\n", encoding="utf-8")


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
    files = set(filter(None, paths)) | ENGINE | USER_FILES | {
        ".gitignore", "AGENTS.md", "CLAUDE.md", "LICENSE", "README.md", "CHANGELOG.md",
        "README.en.md", "requirements.txt", "pyproject.toml", "exp_logger.py",
        "scripts/init_project.py", "scripts/check_clean.py",
        "experiment_manager/module_graph.py", "examples/demo_module_graph.py",
        "experiment_manager/evaluation_protocol.py", "experiment_manager/evaluator.py",
        "scripts/evaluation.py", "configs/evaluation.example.yaml",
        "examples/demo_evaluation.py", "docs/evaluation.md",
        "docs/compatibility.md", "tests/test_compatibility.py", "tests/generate_history.py",
        "tests/fixtures/workspace_v0_3.json", "tests/fixtures/workspace_v0_4.json",
        "configs/env.local.yaml.example", "configs/experiments/example_experiment.yaml",
        "models/README.md", "data/README.md", "data/splits/.gitkeep",
        "runs/.gitkeep", "mlflow_storage/.gitkeep",
    }
    if not {"scripts/doctor.py", "scripts/run_model.py", "experiment_manager/tracker.py"} <= files:
        raise ValueError("Expected a Git checkout with tracked framework sources")
    for rel in sorted(files):
        source = source_file(rel)
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest / rel)


def full_template(dest: Path, name: str, port: int) -> None:
    cfg = yaml.safe_load(source_file("configs/tracking.yaml").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or not all(isinstance(cfg.get(k), dict) for k in ("project", "mlflow")):
        raise ValueError("Invalid template tracking configuration")
    cfg["project"]["name"] = name
    cfg.update(FORMATS, created_with=__version__)
    cfg["mlflow"].update(host="127.0.0.1", port=port, tracking_uri=f"http://127.0.0.1:{port}")
    copy_template(dest)
    configs = dest / "configs"
    (configs / "tracking.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (configs / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    shutil.copyfile(configs / "env.local.yaml.example", configs / "env.local.yaml")
    (dest / "experiments.jsonl").touch()
    rebuild_dashboards(dest)


def initialize(parent: Path, name: str, requested: int | None, *, full=False, archive=False) -> Path:
    if not re.fullmatch(r"[\w-][\w. -]*", name) or name.endswith((" ", ".")):
        raise ValueError("Use a single project name without path separators")
    dest = parent.expanduser().resolve() / name
    if dest == ROOT or ROOT in dest.parents:
        raise ValueError("Choose a destination outside the template")
    if any(key in os.environ for key in
           ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")):
        raise ValueError("Unset Git directory/index overrides before initialization")
    port = choose_port(requested)
    if archive:
        target = parent.expanduser().resolve() / f"{name}.zip"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="research-template-") as temp:
            stage = Path(temp)
            compact_template(stage, name, port)
            with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as out:
                for file in sorted(stage.rglob("*")):
                    if file.is_file():
                        out.write(file, f"{name}/{file.relative_to(stage).as_posix()}")
        print(f"Created {target}")
        return target
    dest.mkdir(parents=True, exist_ok=False)
    try:
        (full_template if full else compact_template)(dest, name, port)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=dest, check=True)
        report = run_doctor(dest)
        if not report["ok"] or report["ledger"]["raw_records"]:
            raise ValueError(f"Workspace self-check failed: {report['structure']}")
    except BaseException:
        # mkdir succeeded exclusively, never remove a pre-existing project.
        shutil.rmtree(dest)
        raise
    print(f"Created {dest} (doctor OK, 0 experiments, independent Git main)")
    print(f"MLflow configured at http://127.0.0.1:{port} (server not started)")
    if not full:
        print("Inside the project, use a management environment and run python -m pip install -r requirements.txt")
        print("Then run research doctor --json or open AGENTS.md with your agent.")
    return dest


def main() -> None:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--path", required=True, type=Path, help="Parent directory")
    parser.add_argument("--port", type=int, help="Default: first free port in 5001-5100")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Legacy developer copy including scripts, tests and docs")
    mode.add_argument("--zip", action="store_true", help="Export a portable compact template without Git metadata")
    args = parser.parse_args()
    try:
        initialize(args.path, args.name, args.port, full=args.full, archive=args.zip)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
