"""Evaluation lifecycle, admission, reproducibility and isolation."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.demo_evaluation import demo
from experiment_manager.evaluator import evaluate
from experiment_manager.compatibility import inspect_workspace
from experiment_manager.query import ExperimentQuery
from experiment_manager.registry import ExperimentRegistry
from exp_logger import ExperimentTracker, log_experiment
from scripts.evaluation import execute


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ws = Path(temp.name).resolve()
        self.reg = ExperimentRegistry(self.ws)
        self.reg.ensure_initialized()
        cfg = self.ws / "configs"
        cfg.mkdir()
        shutil.copy(ROOT / "configs/evaluation.example.yaml", cfg)
        (cfg / "tracking.yaml").write_text("evaluation_required: true")
        (cfg / "models.yaml").write_text(
            "models:\n  my_model: {entrypoint: models/my_model/train.py, env: current}\n"
            "  other: {entrypoint: models/other/train.py, env: current}\n")
        for model in ("my_model", "other"):
            path = self.ws / "models" / model / "train.py"
            path.parent.mkdir(parents=True)
            path.write_text("raise RuntimeError('model must not start')")
        execute(self.ws, "init")
        self.path = cfg / "protocols/protocol_v1.yaml"
        self.plan = yaml.safe_load(self.path.read_text())
        self.args = dict(workspace_root=self.ws, model_name="my_model", modules=[], primary_metric="val_accuracy",
                         resources={"parameter_count": 10000}, seed=42, enable_mlflow=False, quiet=True,
                         config=dict(self.plan["training"]["fixed"]), enable_system_metrics=False)

    def validate(self):
        self.path.write_text(yaml.safe_dump(self.plan), encoding="utf-8")
        return execute(self.ws, "validate")

    def run_score(self, candidate=False, **overrides):
        with ExperimentTracker(**{**self.args, **overrides}, candidate=candidate) as tr:
            tr.log_predictions([0, 1, 1, 0], [0, 1, 1, 1], step=0)
            tr.log_predictions([0, 1, 1, 0], [0, 1, 0, 1], step=1)
            return tr.finish()

    def approve(self):
        token = execute(self.ws, "status")["approval_digest"]
        return execute(self.ws, "freeze", approve=token)

    def test_parent_checked_before_launch_and_run_creation(self):
        self.validate()
        self.run_score(True)
        self.approve()
        before = self.reg.ledger_file.read_bytes()
        cfg = self.ws / "bad.yaml"
        cfg.write_text(yaml.safe_dump({"training": {**self.args["config"], "seed": 42},
                                       "resources": self.args["resources"], "modules": ["A"],
                                       "parent_id": "exp_999"}))
        for extra in (["--dry-run", "--json"], []):
            proc = subprocess.run([sys.executable, "-B", ROOT / "scripts/run_model.py", "--workspace", self.ws,
                                   "--model", "my_model", "--config", cfg, *extra], capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"Parent experiment does not exist: exp_999", proc.stderr)
            self.assertNotIn(b"model must not start", proc.stderr)
        tracker = ExperimentTracker(**self.args, parent_id="exp_999")
        with self.assertRaisesRegex(ValueError, "Parent experiment"):
            tracker.start()
        self.assertFalse(tracker.run_dir.exists())
        self.assertEqual(self.reg.ledger_file.read_bytes(), before)

    def test_partial_freeze_retries_only_with_original_approval(self):
        self.plan["statistics"].update(seeds=[42, 43], min_runs=2)
        self.validate()
        self.run_score(True)
        self.run_score(True, seed=43)
        token = execute(self.ws, "status")["approval_digest"]
        commit = ExperimentRegistry.commit_record

        def interrupt(reg, payload, **kwargs):
            if payload["seed"] == 43:
                raise OSError("simulated interruption")
            return commit(reg, payload, **kwargs)

        with patch.object(ExperimentRegistry, "commit_record", interrupt), self.assertRaises(OSError):
            execute(self.ws, "freeze", approve=token)
        first = self.reg.ledger_file.read_bytes()
        self.assertEqual(len(first.splitlines()), 1)
        report = inspect_workspace(self.ws)
        self.assertFalse(report["ok"])
        self.assertEqual(report["recovery"], "retry_freeze")
        self.assertEqual(report["missing_baseline_seeds"], ["43"])
        self.assertEqual(execute(self.ws, "status")["status"], "freeze_pending")
        with self.assertRaises(ValueError):
            self.run_score()
        with self.assertRaises(ValueError):
            execute(self.ws, "freeze", approve="wrong")
        self.assertEqual(self.reg.ledger_file.read_bytes(), first)
        for _ in range(2):
            self.assertEqual(execute(self.ws, "freeze", approve=token)["baseline_ids"], ["exp_001", "exp_002"])
        self.assertTrue(self.reg.ledger_file.read_bytes().startswith(first))
        self.assertEqual(len(self.reg.load_records()), 2)
        self.assertTrue(inspect_workspace(self.ws)["ok"])

    def test_freeze_before_first_row_requires_intact_evidence(self):
        self.validate()
        candidate = self.run_score(True)
        with patch.object(ExperimentRegistry, "commit_record", side_effect=OSError), self.assertRaises(OSError):
            self.approve()
        for args in (["update", "--check"], ["update", "--dry-run"], ["agent-guide"]):
            proc = subprocess.run([sys.executable, "-B", "-m", "experiment_manager", "--workspace", self.ws,
                                   *args, "--json"], cwd=ROOT, capture_output=True)
            self.assertEqual(proc.returncode, 1)
            report = json.loads(proc.stdout)
            self.assertEqual(report["recovery"], "retry_freeze")
            if "agent-guide" in args:
                self.assertIn("research eval freeze", report["next_step"])
            if "--dry-run" in args:
                self.assertEqual(report["plan"]["decision"], "retry_freeze")
        self.assertEqual(self.reg.load_records(), [])
        (self.ws / candidate["result_path"]).write_text("{}")
        report = inspect_workspace(self.ws)
        self.assertFalse(report["ok"])
        self.assertNotIn("recovery", report)
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.approve()

    def test_lost_completed_baseline_is_not_interrupted_freeze(self):
        self.validate()
        self.run_score(True)
        self.approve()
        self.reg.ledger_file.write_bytes(b"")
        self.reg.sync_state_file.write_text("{}")
        report = inspect_workspace(self.ws)
        self.assertFalse(report["ok"])
        self.assertNotIn("recovery", report)
        with self.assertRaisesRegex(ValueError, "Missing verified baseline"):
            self.approve()
        self.assertEqual(self.reg.ledger_file.read_bytes(), b"")

    def test_cli_workflow_in_new_project(self):
        report = demo()
        self.assertEqual(report["baseline_ids"], ["exp_001"])
        self.assertEqual(report["best"], "exp_002")
        self.assertEqual(report["edges"][0]["gain_add"], 0.25)

    def test_draft_no_bypass_or_early_registration(self):
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.run_score()
        self.validate()
        with self.assertRaises(ValueError):
            self.reg.commit_record({"metrics": {"val_metric": 1}})
        with self.assertRaises(ValueError):
            self.approve()
        row = self.run_score(True)
        self.assertEqual(row["best_epoch"], 0)
        self.assertFalse(self.reg.load_records())
        self.assertFalse((self.ws / "LEADERBOARD.md").exists())
        with self.assertRaises(ValueError):
            execute(self.ws, "freeze", approve="wrong")
        self.approve()
        self.approve()
        base, = self.reg.load_records()
        self.assertTrue(base["verified_baseline"])
        self.assertTrue((self.ws / base["result_path"]).is_file())
        self.assertEqual(base["metrics"], {"val_accuracy": 0.75})
        with self.assertRaises(ValueError):
            self.run_score(is_baseline=True)

    def test_candidate_rejection_and_tamper(self):
        self.plan["baseline"]["reference"] = 0.9
        self.validate()
        self.run_score(True)
        self.assertFalse(execute(self.ws, "status")["passed"])
        with self.assertRaises(ValueError):
            self.approve()
        self.plan["baseline"]["reference"] = 0.75
        self.validate()
        candidate = self.run_score(True)
        (self.ws / candidate["result_path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.approve()
        self.assertEqual(self.reg.load_records(), [])

    def test_imported_predictions_not_manual_scores(self):
        self.validate()
        self.run_score(True)
        self.approve()
        self.args.pop("enable_system_metrics")
        with self.assertRaises(ValueError):
            log_experiment(**self.args, metrics={"val_accuracy": 1}, change="manual")
        row = log_experiment(**{**self.args, "modules": ["A"]}, metrics={}, change="add A",
                             validation_predictions=[(0, [0, 1], [0, 1])])
        self.assertEqual(row["verdict"], "keep")
        with self.assertRaises(ValueError):
            self.reg.add_amendment(row["exp_id"], {"metrics": {"val_accuracy": 0}})

    def test_training_resources_metric_override_and_launch_guard(self):
        self.validate()
        self.run_score(True)
        self.approve()
        for override in (dict(seed=123), dict(resources={"parameter_count": 20000}),
                         dict(config={**self.args["config"], "lr": 0.002}),
                         dict(config={**self.args["config"], "additional": True}),
                         dict(model_name="other"), dict(primary_metric="test_accuracy"),
                         dict(higher_is_better=False), dict(min_delta=0.1)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.run_score(**override)
        cfg = self.ws / "bad.yaml"
        cfg.write_text(yaml.safe_dump({"training": {**self.args["config"], "seed": 42, "lr": 0.2},
                                      "resources": self.args["resources"], "modules": ["A"]}))
        proc = subprocess.run([sys.executable, "-B", ROOT / "scripts/run_model.py", "--workspace", self.ws,
                               "--model", "my_model", "--config", cfg], capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn(b"Fixed training parameter changed", proc.stderr)
        self.assertNotIn(b"model must not start", proc.stderr)
        with ExperimentTracker(**self.args) as tr:
            with self.assertRaises(ValueError):
                tr.log_metrics({"val_accuracy": 1.0})
            with self.assertRaises(ValueError):
                tr.finish(metrics={"val_accuracy": 1.0})
            self.assertEqual(tr.finish()["status"], "invalid")
        self.assertEqual(len(ExperimentQuery(self.ws).graph("exp_001")["nodes"]), 1)

    def test_locked_file_and_protocol_drift_even_at_commit(self):
        code = self.ws / "trainer.py"
        code.write_text("# v1")
        self.plan["locked_files"] = ["trainer.py"]
        self.validate()
        self.run_score(True)
        self.approve()
        tr = ExperimentTracker(**self.args).start()
        tr.log_predictions([1], [1], step=0)
        code.write_text("# v2")
        with self.assertRaisesRegex(ValueError, "changed"):
            tr.finish()
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_score()
        code.write_text("# v1")
        self.plan["statistics"]["min_delta"] = 0.1
        self.path.write_text(yaml.safe_dump(self.plan))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_score()
        self.assertEqual(len(self.reg.load_records()), 1)

    def test_new_version_and_invalidation_keep_raw_facts(self):
        self.validate()
        self.run_score(True)
        self.approve()
        original = self.reg.ledger_file.read_bytes()
        execute(self.ws, "invalidate", reason="wrong metric")
        self.assertEqual(self.reg.ledger_file.read_bytes(), original)
        self.assertEqual(ExperimentQuery(self.ws).best(), [])
        with self.assertRaises(ValueError):
            self.run_score()
        with self.assertRaises(ValueError):
            execute(self.ws, "init")
        execute(self.ws, "init", name="v2")
        execute(self.ws, "validate")
        self.run_score(True)
        self.approve()
        first, second = self.reg.load_records()
        self.assertNotEqual(first["group_key"], second["group_key"])
        self.assertEqual(second["verdict"], "baseline")
        execute(self.ws, "archive", reason="finished")
        with self.assertRaises(ValueError):
            self.run_score()

    def test_multiseed_and_selection(self):
        self.plan["statistics"].update(seeds=[42, 43], min_runs=2)
        self.plan["evaluation"]["selection"] = "last"
        self.plan["baseline"]["reference"] = 0.5
        self.validate()
        self.run_score(True)
        with self.assertRaises(ValueError):
            self.approve()
        self.run_score(True, seed=43)
        report = execute(self.ws, "status")
        self.assertEqual((report["mean"], report["std"]), (0.5, 0))
        self.approve()
        with self.assertRaises(ValueError):
            self.reg.aggregate_multiseed(["exp_001"])
        with self.assertRaises(ValueError):
            self.reg.aggregate_multiseed(["exp_001", "exp_001"])
        summary, _ = self.reg.aggregate_multiseed(["exp_001", "exp_002"])
        self.assertTrue(summary["verified_baseline"])
        self.assertEqual(summary["seed_summary"]["val_accuracy"]["n_valid"], 2)

    def test_comparison_allowed_values_and_budget(self):
        self.plan.update(mode="comparison")
        self.plan["training"]["fixed"].pop("lr")
        self.plan["training"]["tunable"] = {"lr": [0.001, 0.002]}
        self.args["modules"] = None
        self.validate()
        self.run_score(True)
        self.approve()
        row = self.run_score(model_name="other")
        self.assertEqual(row["baseline_id"], "exp_001")
        for rate in (0.003, 0.002):
            with self.assertRaises(ValueError):
                self.run_score(model_name="other", config={**self.args["config"], "lr": rate})

    def test_custom_evaluator_and_self_test(self):
        self.plan["evaluation"].update(metric="custom", file="metric.py")
        code = self.ws / "metric.py"
        code.write_text("def evaluate(y, p): return 0.0")
        with self.assertRaisesRegex(ValueError, "self-test"):
            self.validate()
        code.write_text("def evaluate(y, p): return sum(a==b for a,b in zip(y,p))/len(y)")
        self.validate()
        self.run_score(True)
        self.approve()
        code.write_text("raise RuntimeError('must not execute after change')")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_score()

    def test_metric_implementations(self):
        self.assertAlmostEqual(evaluate({"metric": "macro_f1", "labels": [0, 1]}, [0, 1], [0, 0]), 1/3)
        self.assertEqual(evaluate({"metric": "mae"}, [0, 2], [0, 0]), 1)
        self.assertEqual(evaluate({"metric": "mse"}, [0, 2], [0, 0]), 2)
        for values in ([], [0, 1], [float("nan")]):
            with self.assertRaises(ValueError):
                evaluate({"metric": "mae"}, [1], values)
