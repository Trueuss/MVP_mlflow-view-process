"""Exercise the user-facing commands outside the template working directory."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class TemplateToolsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name).resolve()
        self.project = self.parent / "独立 Test"

    def cli(self, script, *args, success=True, root=ROOT):
        result = subprocess.run(
            [sys.executable, "-B", root / "scripts" / script, *args],
            cwd=self.parent, capture_output=True, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1"}, timeout=45,
        )
        self.assertEqual(result.returncode, 0 if success else (1 if script == "check_clean.py" else 2),
                         result.stdout + result.stderr)
        return result.stdout

    def create(self, *extra, **kwargs):
        return self.cli("init_project.py", "--full", "--name", self.project.name, "--path", self.parent,
                        *extra, **kwargs)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.project).strip()

    def audit(self, clean=False):
        return json.loads(self.cli("check_clean.py", "--workspace", self.project, "--json",
                                   success=clean))["issues"]

    def test_independent_workspace(self):
        self.create()
        ws = self.project
        self.assertTrue((ws / ".git").is_dir())
        self.assertEqual(self.git("remote"), b"")
        self.assertEqual(self.git("symbolic-ref", "--short", "HEAD"), b"main")
        self.git("check-ignore", "configs/env.local.yaml")
        self.assertTrue((ws / "configs/env.local.yaml").is_file())
        for rel in ("CHANGELOG.md", "docs/evaluation.md", "configs/evaluation.example.yaml",
                    "examples/demo_evaluation.py", "scripts/evaluation.py"):
            self.assertTrue((ws / rel).is_file(), rel)
        self.assertFalse((ws / "configs/protocols").exists())
        self.assertIn("scripts/evaluation.py status", (ws / "LEADERBOARD.md").read_text(encoding="utf-8"))
        self.assertEqual((ws / "experiments.jsonl").read_bytes(), b"")
        for board in ("LEADERBOARD.md", "EXPERIMENT_TREE.md"):
            self.assertIn("`0`", (ws / board).read_text(encoding="utf-8"))
        cfg = yaml.safe_load((ws / "configs/tracking.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["project"]["name"], ws.name)
        self.assertTrue(cfg["evaluation_required"])
        port = cfg["mlflow"]["port"]
        self.assertTrue(5001 <= port <= 5100)
        report = json.loads(self.cli("doctor.py", "--json", "--workspace", ws, root=ws))
        self.assertTrue(report["ok"])
        self.assertEqual(report["mlflow"]["tracking_uri"], f"http://127.0.0.1:{port}")
        self.assertEqual(report["structure"]["registered_models"], [])
        self.assertEqual(report["ledger"]["raw_records"], 0)
        stages = json.loads(subprocess.check_output(
            [sys.executable, "-B", ws / "examples/demo_module_graph.py", "--json"], cwd=ws))
        self.assertEqual(stages[-1]["best_id"], "exp_005")
        self.assertEqual((ws / "experiments.jsonl").read_bytes(), b"")

    def test_reject_overwrite_and_escape(self):
        self.project.mkdir()
        marker = self.project / "keep"
        marker.write_bytes(b"keep")
        self.create(success=False)
        self.assertEqual(marker.read_bytes(), b"keep")
        for parent, name in [(self.parent, "../escape"), (ROOT, "nested"), (self.parent, ".")]:
            self.cli("init_project.py", "--path", parent, "--name", name, success=False)

    def test_port_conflict(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            port = str(sock.getsockname()[1])
            self.create("--port", port, success=False)
            self.assertFalse(self.project.exists())
        self.create("--port", port)
        cfg = yaml.safe_load((self.project / "configs/tracking.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["mlflow"]["tracking_uri"], "http://127.0.0.1:" + port)

    def commit(self):
        self.git("add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")

    def test_ignored_artifacts_detected_even_with_clean_git(self):
        self.create()
        ws = self.project
        (ws / "configs/env.local.yaml").unlink()
        self.commit()
        self.assertEqual(self.audit(clean=True), {})
        for rel in ("configs/env.local.yaml", "data/private.csv", "runs/log.txt",
                    "mlflow_storage/mlflow.db", "models/test.pt", "weights.pth"):
            (ws / rel).write_bytes(b"fixture")
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.assertEqual(set(self.audit()), {"local", "data", "runs", "mlflow_storage", "models", "weights"})
        self.assertEqual((ws / "data/private.csv").read_bytes(), b"fixture")

    def test_dirty_source_does_not_seed_research_data(self):
        self.create()
        ws = self.project
        for rel in ("experiments.jsonl", "experiments_amendments.jsonl", "configs/env.local.yaml",
                    "models/train.py", "configs/experiments/private.yaml", "runs/output.txt"):
            (ws / rel).write_bytes(b"private")
        (ws / "configs/models.yaml").write_bytes(b"models: {custom: {}}")
        (ws / "unknown").mkdir()
        self.commit()
        issues = self.audit()
        self.assertTrue({"registry", "ledger", "local", "unexpected_directory"} <= issues.keys())
        self.cli("init_project.py", "--full", "--path", self.parent, "--name", "fresh", root=ws)
        fresh = self.parent / "fresh"
        self.assertEqual((fresh / "experiments.jsonl").read_bytes(), b"")
        for rel in ("experiments_amendments.jsonl", "models/train.py",
                    "configs/experiments/private.yaml", "runs/output.txt"):
            self.assertFalse((fresh / rel).exists())
        self.assertNotIn(b"private", (fresh / "configs/env.local.yaml").read_bytes())
        (ws / "configs/models.yaml").write_bytes(b"models: [")
        self.assertTrue({"registry", "git"} <= self.audit().keys())

    def test_missing_source_rolls_back_only_new_directory(self):
        self.create()
        self.commit()
        (self.project / "configs/env.local.yaml.example").unlink()
        self.cli("init_project.py", "--full", "--path", self.parent, "--name", "incomplete",
                 root=self.project, success=False)
        self.assertFalse((self.parent / "incomplete").exists())
        self.assertTrue((self.project / "scripts/init_project.py").is_file())
