"""Tests for checkpoint protection rules and strict filesystem safety guards."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.checkpoint_manager import CheckpointManager
from experiment_manager.registry import ExperimentRegistry


class TestCheckpointManager(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._ext_tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.ext = Path(self._ext_tmp.name)
        self.reg = ExperimentRegistry(workspace_root=self.ws)
        self.mgr = CheckpointManager(workspace_root=self.ws)

    def tearDown(self) -> None:
        self._tmp.cleanup()
        self._ext_tmp.cleanup()

    def _mk_file(self, rel_or_abs: str | Path, content: bytes = b"WEIGHTS") -> Path:
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.ws / p
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        return p

    def test_protection_rules_and_dry_run_default(self) -> None:
        f_base = self._mk_file("runs/r1/base.pt", b"a" * 100)
        f_best = self._mk_file("runs/r2/best.pt", b"b" * 200)
        f_disc_clean = self._mk_file("runs/r3/discard.pt", b"c" * 300)
        f_ablation = self._mk_file("runs/r4/ablation.pt", b"d" * 400)
        f_paper = self._mk_file("runs/r5/paper.pt", b"e" * 500)
        f_dep_parent = self._mk_file("runs/r6/parent.pt", b"f" * 600)
        f_child = self._mk_file("runs/r7/child.pt", b"g" * 700)
        f_pending = self._mk_file("runs/r8/pending.pt", b"h" * 800)
        f_log_not_weight = self._mk_file("runs/r9/result.json", b"{}")
        f_outside = self._mk_file(self.ext / "external.pt", b"z" * 900)
        f_dir = self.ws / "runs" / "r10_dir"
        f_dir.mkdir(parents=True, exist_ok=True)

        common = {"dataset": "DS", "primary_metric": "val_f1", "higher_is_better": True, "status": "completed"}
        self.reg.commit_record({**common, "run_uid": "r1", "metrics": {"val_f1": 0.80}, "checkpoint_path": "runs/r1/base.pt", "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r2", "metrics": {"val_f1": 0.90}, "checkpoint_path": "runs/r2/best.pt", "sync_status": "synced"})
        r3, _ = self.reg.commit_record({**common, "run_uid": "r3", "metrics": {"val_f1": 0.70}, "checkpoint_path": "runs/r3/discard.pt", "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r4", "metrics": {"val_f1": 0.71}, "checkpoint_path": "runs/r4/ablation.pt", "is_ablation": True, "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r5", "metrics": {"val_f1": 0.72}, "checkpoint_path": "runs/r5/paper.pt", "is_formal_paper": True, "sync_status": "synced"})
        r6, _ = self.reg.commit_record({**common, "run_uid": "r6", "metrics": {"val_f1": 0.73}, "checkpoint_path": "runs/r6/parent.pt", "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r7", "parent_id": r6["exp_id"], "metrics": {"val_f1": 0.74}, "checkpoint_path": "runs/r7/child.pt", "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r8", "metrics": {"val_f1": 0.75}, "checkpoint_path": "runs/r8/pending.pt", "sync_status": "pending_sync"})
        self.reg.commit_record({**common, "run_uid": "r9", "metrics": {"val_f1": 0.60}, "checkpoint_path": "runs/r9/result.json", "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r10", "metrics": {"val_f1": 0.61}, "checkpoint_path": str(f_outside), "sync_status": "synced"})
        self.reg.commit_record({**common, "run_uid": "r11", "metrics": {"val_f1": 0.62}, "checkpoint_path": "runs/r10_dir", "sync_status": "synced"})

        report = self.mgr.clean()  # default dry-run
        self.assertEqual(report["mode"], "dry_run")
        cand_ids = {c["exp_id"] for c in report["candidates"]}
        # Only r3 (exploratory discard) and r7 (discard without child) are candidates
        self.assertEqual(cand_ids, {r3["exp_id"], "exp_007"})
        self.assertEqual(report["deleted_count"], 0)
        self.assertTrue(f_disc_clean.is_file())

        blocked_reasons = {b["exp_id"]: b["blocked_reason"] for b in report["blocked"]}
        self.assertIn("blocked_extension", blocked_reasons["exp_009"])
        self.assertEqual(blocked_reasons["exp_010"], "blocked_outside_workspace")
        self.assertEqual(blocked_reasons["exp_011"], "blocked_directory")

        # Missing confirm_delete keeps dry-run!
        report2 = self.mgr.clean(dry_run=False, execute=True, confirm_delete=False)
        self.assertEqual(report2["mode"], "dry_run")
        self.assertTrue(f_disc_clean.is_file())

        # Explicit execute + confirm_delete deletes ONLY verified candidates
        report3 = self.mgr.clean(dry_run=False, execute=True, confirm_delete=True)
        self.assertEqual(report3["mode"], "execute")
        self.assertEqual(report3["deleted_count"], 2)
        self.assertFalse(f_disc_clean.exists())
        self.assertFalse(f_child.exists())
        for kept in (f_base, f_best, f_ablation, f_paper, f_dep_parent, f_pending, f_log_not_weight, f_outside):
            self.assertTrue(kept.exists(), f"Protected file was unexpectedly deleted: {kept}")
        self.assertTrue(f_dir.is_dir())

    def test_symlink_guard_blocks_traversal(self) -> None:
        self._mk_file("runs/sym/model.pt", b"sym")
        self.reg.commit_record(
            {
                "run_uid": "s1",
                "metrics": {"val_f1": 0.9},
                "primary_metric": "val_f1",
                "status": "completed",
                "sync_status": "synced",
            }
        )
        self.reg.commit_record(
            {
                "run_uid": "s2",
                "metrics": {"val_f1": 0.5},
                "primary_metric": "val_f1",
                "status": "completed",
                "checkpoint_path": "runs/sym/model.pt",
                "sync_status": "synced",
            }
        )
        # Mock symlink detection so this test works cleanly without Windows admin symlink privileges.
        with mock.patch.object(Path, "is_symlink", return_value=True):
            safe, reason, _ = self.mgr.validate_deletable_file("runs/sym/model.pt")
            self.assertFalse(safe)
            self.assertEqual(reason, "blocked_symlink")


if __name__ == "__main__":
    unittest.main()
