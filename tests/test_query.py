"""Tests for ExperimentQuery API and CLI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.query import ExperimentQuery, run_query_cli
from experiment_manager.registry import ExperimentRegistry


class TestQuery(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        reg = ExperimentRegistry(workspace_root=self.ws)
        reg.commit_record(
            {
                "run_uid": "q1",
                "model": "Model_A",
                "dataset": "DS",
                "hypothesis": "baseline model",
                "change": "init",
                "params": {"lr": 1e-3, "hidden": 64},
                "metrics": {"val_f1": 0.80, "val_loss": 0.40},
                "primary_metric": "val_f1",
                "status": "completed",
            }
        )
        reg.commit_record(
            {
                "run_uid": "q2",
                "parent_id": "exp_001",
                "model": "Model_A",
                "dataset": "DS",
                "hypothesis": "attention helps",
                "change": "add attention",
                "params": {"lr": 5e-4, "hidden": 64},
                "metrics": {"val_f1": 0.85, "val_loss": 0.32},
                "primary_metric": "val_f1",
                "status": "completed",
            }
        )
        reg.commit_record(
            {
                "run_uid": "q3",
                "parent_id": "exp_002",
                "model": "Model_B",
                "dataset": "DS",
                "hypothesis": "bigger lr",
                "change": "lr=1e-2",
                "params": {"lr": 1e-2, "hidden": 64},
                "metrics": {"val_f1": 0.72, "val_loss": 0.55},
                "primary_metric": "val_f1",
                "status": "completed",
            }
        )
        self.query = ExperimentQuery(workspace_root=self.ws)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_query_methods(self) -> None:
        best = self.query.best()
        self.assertEqual(len(best), 1)
        self.assertEqual(best[0]["best"]["exp_id"], "exp_002")

        recent = self.query.recent(2)
        self.assertEqual([r["exp_id"] for r in recent], ["exp_003", "exp_002"])

        cmp = self.query.compare(["exp_001", "exp_002"])
        self.assertTrue(cmp["comparable"])
        self.assertIn("lr", cmp["param_diff"])
        self.assertAlmostEqual(cmp["metric_comparison"]["val_f1"]["exp_002"]["delta_vs_first"], 0.05)

        discards = self.query.filter_runs(verdict="discard")
        self.assertEqual([r["exp_id"] for r in discards], ["exp_003"])

        kw = self.query.filter_runs(keyword="attention")
        self.assertEqual([r["exp_id"] for r in kw], ["exp_002"])

        lin = self.query.lineage("exp_002")
        self.assertEqual([a["exp_id"] for a in lin["ancestors"]], ["exp_001"])
        self.assertEqual([d["exp_id"] for d in lin["descendants"]], ["exp_003"])

    def test_cli_json_and_human_outputs(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_query_cli(["--workspace", str(self.ws), "--compare", "exp_001", "exp_002", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["comparable"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = run_query_cli(["--workspace", str(self.ws), "--best"])
        self.assertEqual(rc2, 0)
        self.assertIn("exp_002", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
