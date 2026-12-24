"""Tests for ExperimentTracker lifecycle, exceptions, no-git digest, secret redaction, and concurrency."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp_logger import ExperimentTracker, amend_experiment, log_experiment
from experiment_manager.registry import ExperimentRegistry


def _subproc_worker(ws: str, idx: int) -> str:
    code = (
        "import sys; sys.path.insert(0, %r); "
        "from exp_logger import log_experiment; "
        "r = log_experiment(change='sp_%d', metrics={'val_f1': 0.7+%d*0.01}, "
        "primary_metric='val_f1', run_uid='sp_uid_%d', workspace_root=%r, "
        "enable_mlflow=False, auto_rebuild_dashboards=False, quiet=True); "
        "print(r['exp_id'])"
        % (str(ROOT), idx, idx, idx, ws)
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return proc.stdout.strip()


class TestTrackerAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_context_manager_normal_and_idempotent_finish(self) -> None:
        with ExperimentTracker(
            project="Proj",
            experiment="Exp",
            model_name="MLP",
            dataset="D1",
            hypothesis="Test normal flow",
            change="baseline",
            primary_metric="val_f1",
            config={"lr": 1e-3, "api_key": "SUPER_SECRET_123", "epochs": 3},
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        ) as tracker:
            for ep in range(3):
                tracker.log_metrics({"train_loss": 1.0 - 0.2 * ep, "val_f1": 0.7 + 0.05 * ep}, step=ep)
            rec1 = tracker.finish(notes="done")
            rec2 = tracker.finish(notes="duplicate call")

        self.assertEqual(rec1["exp_id"], rec2["exp_id"])
        self.assertEqual(rec1["verdict"], "baseline")
        self.assertEqual(rec1["best_epoch"], 2)
        self.assertEqual(rec1["git_commit"], "no-git")
        self.assertEqual(rec1["params"]["api_key"], "***REDACTED***")
        self.assertGreaterEqual(rec1["duration_sec"], 0.0)
        self.assertTrue((self.ws / rec1["result_path"]).is_file())
        self.assertTrue((self.ws / rec1["run_dir"] / "train_log.json").is_file())
        self.assertTrue((self.ws / "LEADERBOARD.md").is_file())
        self.assertTrue((self.ws / "EXPERIMENT_TREE.md").is_file())

        # Ensure secret never leaked into config.json or ledger
        cfg_txt = (self.ws / rec1["run_dir"] / "config.json").read_text(encoding="utf-8")
        ledger_txt = (self.ws / "experiments.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("SUPER_SECRET_123", cfg_txt)
        self.assertNotIn("SUPER_SECRET_123", ledger_txt)

    def test_exception_capture_and_amendment(self) -> None:
        with self.assertRaises(ValueError):
            with ExperimentTracker(
                project="Proj",
                experiment="Exp",
                model_name="Broken",
                dataset="D1",
                change="trigger error",
                primary_metric="val_f1",
                workspace_root=self.ws,
                enable_mlflow=False,
                quiet=True,
            ) as tr:
                tr.log_metrics({"train_loss": 0.9, "val_f1": 0.3}, step=0)
                raise ValueError("Simulated divergence")

        reg = ExperimentRegistry(workspace_root=self.ws)
        records = reg.load_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "failed")
        self.assertIsNone(records[0]["verdict"])
        self.assertEqual(records[0]["error_type"], "ValueError")
        self.assertIn("Simulated divergence", records[0]["error_message"])

        amend_experiment(
            records[0]["exp_id"],
            analysis="Diverged due to exploding lr",
            next_step="Reduce lr by 10x",
            reason="manual review",
            workspace_root=self.ws,
        )
        updated = reg.get_record(exp_id=records[0]["exp_id"])
        self.assertEqual(updated["analysis"], "Diverged due to exploding lr")
        self.assertEqual(updated["next_step"], "Reduce lr by 10x")

    def test_concurrent_threads_and_subprocesses_unique_ids(self) -> None:
        def _thread_job(i: int) -> str:
            r = log_experiment(
                change=f"th_{i}",
                metrics={"val_f1": 0.6 + i * 0.01},
                primary_metric="val_f1",
                run_uid=f"th_uid_{i}",
                workspace_root=self.ws,
                enable_mlflow=False,
                auto_rebuild_dashboards=False,
                quiet=True,
            )
            return r["exp_id"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_thread_job, i) for i in range(6)]
            futs.extend(pool.submit(_subproc_worker, str(self.ws), i) for i in range(4))
            ids = [f.result() for f in futs]

        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(sorted(ids), [f"exp_{i:03d}" for i in range(1, 11)])

        # Confirm valid JSONL with exactly 10 lines
        lines = [ln for ln in (self.ws / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 10)
        for ln in lines:
            json.loads(ln)

    def test_no_git_fallback_and_code_digest(self) -> None:
        src = self.ws / "dummy_train.py"
        src.write_text("x = 1\n", encoding="utf-8")
        r1 = log_experiment(
            change="v1",
            metrics={"val_f1": 0.7},
            primary_metric="val_f1",
            run_uid="cd_1",
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        )
        src.write_text("x = 2\n", encoding="utf-8")
        r2 = log_experiment(
            change="v2",
            metrics={"val_f1": 0.71},
            primary_metric="val_f1",
            run_uid="cd_2",
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        )
        self.assertEqual(r1["git_commit"], "no-git")
        self.assertNotEqual(r1["code_digest"], r2["code_digest"])

    def test_duplicate_log_experiment_run_uid_is_idempotent(self) -> None:
        r1 = log_experiment(
            change="first",
            metrics={"val_f1": 0.80},
            primary_metric="val_f1",
            run_uid="dup_fixed_uid",
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        )
        r2 = log_experiment(
            change="duplicate",
            metrics={"val_f1": 0.99},
            primary_metric="val_f1",
            run_uid="dup_fixed_uid",
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        )
        self.assertEqual(r1["exp_id"], r2["exp_id"])
        self.assertEqual(len(ExperimentRegistry(self.ws).load_raw_records()), 1)


if __name__ == "__main__":
    unittest.main()
