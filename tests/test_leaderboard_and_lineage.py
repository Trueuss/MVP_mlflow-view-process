"""Tests for leaderboard rendering and experiment lineage tree + anomaly detection."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.leaderboard import render_leaderboard, write_leaderboard
from experiment_manager.lineage import analyze_lineage, render_experiment_tree, write_experiment_tree
from experiment_manager.registry import ExperimentRegistry


class TestLeaderboardAndLineage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.reg = ExperimentRegistry(workspace_root=self.ws)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_state_renders_cleanly(self) -> None:
        lb = render_leaderboard([], workspace_root=self.ws)
        tree = render_experiment_tree([])
        self.assertIn("0", lb)
        self.assertIn("0", tree)

    def test_leaderboard_top5_includes_baseline_and_failures(self) -> None:
        base, _ = self.reg.commit_record(
            {
                "run_uid": "b0",
                "model": "BaseModel",
                "dataset": "DS",
                "change": "baseline low score",
                "metrics": {"val_f1": 0.50, "val_acc": 0.60, "val_loss": 0.80},
                "primary_metric": "val_f1",
                "higher_is_better": True,
                "status": "completed",
                "result_path": "runs/2026-12-24/b0/result.json",
            }
        )
        for i in range(1, 7):
            self.reg.commit_record(
                {
                    "run_uid": f"r{i}",
                    "parent_id": base["exp_id"],
                    "model": f"Model{i}",
                    "dataset": "DS",
                    "change": f"improvement {i}",
                    "metrics": {"val_f1": 0.60 + 0.05 * i, "val_acc": 0.70},
                    "primary_metric": "val_f1",
                    "higher_is_better": True,
                    "status": "completed",
                    "result_path": f"runs/2026-12-24/r{i}/result.json",
                }
            )
        self.reg.commit_record(
            {
                "run_uid": "fail_1",
                "parent_id": base["exp_id"],
                "model": "CrashModel",
                "dataset": "DS",
                "change": "bad lr",
                "status": "failed",
                "error_type": "RuntimeError",
                "error_stage": "training",
                "error_message": "CUDA OOM",
                "primary_metric": "val_f1",
            }
        )

        lb_path = write_leaderboard(self.reg, tracking_uri="http://127.0.0.1:5000")
        text = lb_path.read_text(encoding="utf-8")
        # Baseline must still appear even though 6 runs outrank it!
        self.assertIn("exp_001", text)
        self.assertIn("exp_007", text)
        self.assertIn("CUDA OOM", text)
        self.assertIn("最近 10 次实验", text)

        tree_path = write_experiment_tree(self.reg)
        tree_text = tree_path.read_text(encoding="utf-8")
        self.assertIn("exp_001", tree_text)
        self.assertIn("flowchart TD", tree_text)
        self.assertIn("exp_001 --> exp_002", tree_text)

    def test_lineage_detects_missing_parent_and_cycles(self) -> None:
        records = [
            {"exp_id": "exp_001", "parent_id": "exp_002", "change": "A", "metrics": {"val_f1": 0.8}, "primary_metric": "val_f1", "status": "completed", "verdict": "baseline"},
            {"exp_id": "exp_002", "parent_id": "exp_001", "change": "B", "metrics": {"val_f1": 0.82}, "primary_metric": "val_f1", "status": "completed", "verdict": "keep"},
            {"exp_id": "exp_003", "parent_id": "exp_999", "change": "Orphan [x]", "metrics": {"val_f1": 0.7}, "primary_metric": "val_f1", "status": "completed", "verdict": "discard"},
            {"exp_id": "exp_004", "parent_id": "exp_004", "change": "SelfLoop", "metrics": {"val_f1": 0.6}, "primary_metric": "val_f1", "status": "completed", "verdict": "discard"},
        ]
        info = analyze_lineage(records)
        self.assertEqual(len(info["missing_parents"]), 1)
        self.assertEqual(info["missing_parents"][0]["exp_id"], "exp_003")
        self.assertGreaterEqual(len(info["cycles"]), 2)

        rendered = render_experiment_tree(records)
        self.assertIn("循环引用", rendered)
        self.assertIn("缺失父实验", rendered)
        self.assertIn("flowchart TD", rendered)
        # Brackets sanitized inside Mermaid section (text tree may preserve raw text)
        mermaid_section = rendered.split("```mermaid", 1)[1]
        self.assertIn("Orphan (x)", mermaid_section)
        self.assertNotIn("Orphan [x]", mermaid_section)


if __name__ == "__main__":
    unittest.main()
