"""Exercise a portable workspace and installed CLI without importing the checkout."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile
from pathlib import Path

import yaml

from experiment_manager import __version__
from experiment_manager.layout import Layout

ROOT = Path(__file__).resolve().parents[1]
TOP = {"configs", "data", "models", "runs", "README.md", "AGENTS.md", "requirements.txt", ".gitignore"}


class CompactWorkspace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="research-test-")
        self.addCleanup(temp.cleanup)
        self.parent = Path(temp.name).resolve()
        self.ws = self.parent / "项目 One"
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        for key in ("EXP_MANAGER_ROOT", "PYTHONPATH", "EXP_PROTOCOL_DIGEST", "EXP_PLAN_DIGEST"):
            self.env.pop(key, None)

    def command(self, *args, cwd=None, success=True, **env):
        result = subprocess.run(args, cwd=cwd or self.ws, env={**self.env, **env}, timeout=90,
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode == 0, success, (args, result.stdout, result.stderr))
        return result.stdout

    def create(self, *args, **kwargs):
        return self.command(sys.executable, ROOT / "scripts/init_project.py", "--path", self.parent,
                            "--name", self.ws.name, *args, cwd=self.parent, **kwargs)

    def isolated_python(self, name):
        # No network, editable checkout, shared site-packages or training dependencies.
        folder = self.parent / name
        venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(folder)
        exe = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site = self.command(exe, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))").strip()
        shutil.copytree(Path(yaml.__file__).parent, Path(site) / "yaml", ignore=shutil.ignore_patterns("__pycache__"))
        return exe

    def test_default_initializer_and_protections(self):
        self.create()
        self.assertEqual({p.name for p in self.ws.iterdir()}, TOP | {".git"})
        self.assertEqual(self.command("git", "remote"), "")
        self.assertEqual(self.command("git", "symbolic-ref", "--short", "HEAD").strip(), "main")
        self.create(success=False)
        self.assertFalse((self.ws / ".research").exists())
        self.command("git", "check-ignore", ".research/experiments.jsonl")
        self.command("git", "check-ignore", "configs/env.local.yaml")
        self.command("git", "check-ignore", "models/m/weights.pt")
        self.assertIn(__version__, (self.ws / "requirements.txt").read_text())
        self.assertFalse((self.ws / "configs/env.local.yaml").exists())
        self.assertEqual(yaml.safe_load((self.ws / "configs/experiments/example_experiment.yaml")
                                        .read_text(encoding="utf-8"))["project"], self.ws.name)
        (self.ws / "experiments.jsonl").write_text("old")
        with self.assertRaisesRegex(ValueError, "legacy ledger"):
            Layout(self.ws)
        self.assertEqual((self.ws / "experiments.jsonl").read_text(), "old")

    def test_portable_wheel_end_to_end(self):
        self.create("--zip")
        archive = self.parent / (self.ws.name + ".zip")
        with zipfile.ZipFile(archive) as z:
            z.extractall(self.parent)
        self.assertEqual({p.name for p in self.ws.iterdir()}, TOP)
        wheel, = (self.ws / "configs").glob("*.whl")
        with zipfile.ZipFile(wheel) as z:
            self.assertIn("exp_logger.py", z.namelist())
            self.assertFalse(any(p.startswith(("docs/", "tests/", "scripts/", "models/")) for p in z.namelist()))
        python = self.isolated_python("manager")
        training = self.isolated_python("training")
        self.command(sys.executable, "-m", "pip", "--python", python, "install", "--no-index",
                     "--no-deps", "--no-cache-dir", "-r", "requirements.txt")
        exe = python.parent / ("research.exe" if os.name == "nt" else "research")

        def cli(*args, **kwargs):
            return self.command(exe, *args, **kwargs)

        self.assertIn(__version__, cli("--version"))
        local_rules = self.ws / "AGENTS.md"
        local_rules.write_text("Local research constraints", encoding="utf-8")
        version = json.loads(cli("version", "--json"))
        self.assertEqual(version["created_with"], __version__)
        self.assertEqual(version["inferred_fields"], [])
        self.assertTrue(json.loads(cli("update", "--check", "--json"))["compatible"])
        plan = json.loads(cli("update", "--dry-run", "--json"))["plan"]
        self.assertEqual(plan["decision"], "reuse")
        self.assertFalse(plan["install"] or plan["migrate"])
        guidance = json.loads(cli("agent-guide", "--json"))
        self.assertIn("research eval validate", guidance["guide"])
        self.assertIn("update", guidance["commands"])
        self.assertEqual(local_rules.read_text(), "Local research constraints")
        self.assertEqual({p.name for p in self.ws.iterdir()}, TOP)
        self.assertIn(__version__, self.command(python, "-m", "experiment_manager", "--version"))
        self.assertIn("No project found", cli("doctor", "--json", cwd=self.parent, success=False))
        cli("doctor", "--json", EXP_MANAGER_ROOT=str(self.parent), success=False)
        report = json.loads(cli("doctor", "--json", cwd=self.ws / "models"))
        self.assertTrue(report["ok"])
        self.assertEqual(report["layout"], "compact")
        self.assertIn("configs/models.yaml", report["next_step"])
        self.assertEqual(report["ledger"], {"exists": False, "raw_records": 0})
        self.assertEqual(json.loads(cli("eval", "status"))["status"], "uninitialized")
        self.assertEqual(json.loads(cli("best", "--json", "--workspace", self.ws, cwd=self.parent)), [])
        self.assertEqual(json.loads(cli("clean", "--json"))["candidates"], [])
        cli("rebuild")
        self.assertEqual({p.name for p in self.ws.iterdir()}, TOP)

        model = self.ws / "models/my_model"
        model.mkdir()
        shutil.copyfile(ROOT / "examples/minimal_pytorch.py", model / "train.py")
        configs = self.ws / "configs"
        (configs / "models.yaml").write_text(
            "models: {my_model: {entrypoint: models/my_model/train.py, env: train}}", encoding="utf-8")
        (configs / "env.local.yaml").write_text(yaml.safe_dump({"envs": {"train": str(training)}}))
        candidate = configs / "experiments/example_experiment.yaml"
        train = ["run", "--model", "my_model", "--config"]
        cli(*train, candidate, success=False)
        cli("eval", "init")
        cli("eval", "validate")
        external = self.parent / "outside.yaml"
        shutil.copyfile(candidate, external)
        cli(*train, external, "--candidate", "--dry-run", success=False)
        preview = json.loads(cli(*train, candidate, "--candidate", "--dry-run", "--json"))
        self.assertEqual(Path(preview["python_exe"]), training)
        cli(*train, candidate, "--candidate")
        state = self.ws / ".research"
        ledger = state / "experiments.jsonl"
        self.assertFalse(ledger.exists())
        self.assertFalse((self.ws / "LEADERBOARD.md").exists())
        status = json.loads(cli("eval", "status"))
        self.assertEqual(status["mean"], 0.75)
        cli("eval", "freeze", "--approve", "bad", success=False)
        self.assertFalse(ledger.exists())
        # Only this disposable fixture uses synthetic predictions and approval.
        cli("eval", "freeze", "--approve", status["approval_digest"])
        self.assertEqual(len(ledger.read_text(encoding="utf-8").splitlines()), 1)
        record = json.loads(ledger.read_text(encoding="utf-8"))
        self.assertEqual(record["framework_version"], __version__)
        self.assertEqual(record["evaluation_version"], 1)
        entry = json.loads((configs / "protocols/state.json").read_text(encoding="utf-8"))["versions"][status["protocol_id"]]
        self.assertIn("@evaluation_rules.py", entry["hashes"])
        self.assertNotIn("@tracker.py", entry["hashes"])
        engine = Path(self.command(python, "-c", "import experiment_manager as m; print(m.__file__)").strip()).parent
        self.assertIn(self.parent, engine.parents)
        tracker = engine / "tracker.py"
        tracker.write_bytes(tracker.read_bytes() + b"\n# logging-only change\n")
        frozen = json.loads(cli("update", "--check", "--json"))
        self.assertFalse(frozen["legacy_fingerprint"])
        self.assertEqual(frozen["protocol_id"], status["protocol_id"])
        evaluator = engine / "evaluator.py"
        original = evaluator.read_bytes()
        evaluator.write_bytes(original + b"\n# changed evaluator\n")
        blocked = json.loads(cli("update", "--dry-run", "--json", success=False))
        self.assertEqual(blocked["plan"]["decision"], "blocked")
        self.assertIn("evaluator changed", blocked["errors"][0])
        evaluator.write_bytes(original)
        board = self.ws / "LEADERBOARD.md"
        graph = self.ws / "EXPERIMENT_GRAPH.md"
        self.assertTrue(board.exists())
        self.assertFalse(graph.exists())
        self.assertNotIn(graph.name, board.read_text(encoding="utf-8"))
        cfg = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        cfg.update(modules=["A"], parent_id="exp_001", change="Add A")
        cfg["retention"]["is_ablation"] = True
        trial = candidate.with_name("add_a.yaml")
        trial.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        cli(*train, trial)
        trial_record = json.loads(ledger.read_text(encoding="utf-8").splitlines()[-1])
        self.assertTrue(trial_record["is_ablation"] and trial_record["retain_checkpoint"])
        self.assertEqual(json.loads(cli("graph", "exp_001", "--json"))["best_id"], "exp_002")
        self.assertTrue(graph.is_file())
        self.assertIn(graph.name, board.read_text(encoding="utf-8"))
        self.assertNotIn("scripts/", board.read_text(encoding="utf-8"))
        self.command(python, "-c", "from exp_logger import amend_experiment; "
                     "amend_experiment('exp_002', analysis='synthetic check', reason='fixture')")
        self.assertTrue((state / "amendments.jsonl").is_file())
        self.command(python, "-c", "from experiment_manager import ExperimentRegistry; "
                     "ExperimentRegistry().update_sync_state('fixture', {'sync_status':'pending_sync'})")
        self.assertTrue((state / "sync_state.json").exists())
        self.assertEqual({p.name for p in self.ws.iterdir()}, TOP | {board.name, graph.name, state.name})
        self.assertFalse((state / "mlflow").exists())
        before = ledger.read_bytes()
        cli("eval", "invalidate", "--reason", "synthetic protocol test")
        self.assertEqual(json.loads(cli("best", "--json")), [])
        self.assertEqual(ledger.read_bytes(), before)
        self.assertIn("invalid", board.read_text(encoding="utf-8"))
