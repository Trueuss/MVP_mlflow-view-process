"""End-to-end CLI demo with synthetic predictions in a disposable project."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

def demo():
    with tempfile.TemporaryDirectory() as temp:
        ws = Path(temp) / "demo"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
        env.pop("EXP_MANAGER_ROOT", None)

        def cli(script, *args, cwd=ws):
            command = [sys.executable, cwd / "scripts" / script, *args]
            result = subprocess.run(command, cwd=cwd, capture_output=True, encoding="utf-8", env=env)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            return result.stdout

        cli("init_project.py", "--full", "--name", ws.name, "--path", temp, cwd=ROOT)
        model = ws / "models/my_model"
        model.mkdir()
        shutil.copyfile(ws / "examples/minimal_pytorch.py", model / "train.py")
        (ws / "configs/models.yaml").write_text(
            "models: {my_model: {entrypoint: models/my_model/train.py, env: default}}", encoding="utf-8")
        cli("evaluation.py", "init")
        cli("evaluation.py", "validate")
        path = ws / "configs/experiments/example_experiment.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cli("run_model.py", "--candidate", "--model", "my_model", "--config", path)
        if (ws / "experiments.jsonl").stat().st_size:
            raise RuntimeError("Candidate leaked into formal ledger")
        report = json.loads(cli("evaluation.py", "status"))
        # Only this disposable synthetic fixture auto-approves its known answer.
        if report["mean"] != 0.75 or not report["passed"]:
            raise RuntimeError(report)
        frozen = json.loads(cli("evaluation.py", "freeze", "--approve", report["approval_digest"]))
        cfg["parent_id"] = "exp_001"
        cfg["modules"] = ["A"]
        cfg["resources"]["parameter_count"] = 10300
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        cli("run_model.py", "--model", "my_model", "--config", path)
        graph = json.loads(cli("query_experiments.py", "--graph", "exp_001", "--json"))
        return {"synthetic": True, "candidate_mean": report["mean"], **frozen,
                "best": graph["best_id"], "edges": graph["edges"]}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
