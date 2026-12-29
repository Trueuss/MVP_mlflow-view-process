"""Tests for append-only registry, comparability grouping, verdicts, and multi-seed summary."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.registry import ExperimentRegistry
from experiment_manager.utils import compute_split_digest


class TestRegistryAndVerdict(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        self.reg = ExperimentRegistry(workspace_root=self.ws)
        self.split_a = compute_split_digest(range(100), range(100, 120), range(120, 140))
        self.split_b = compute_split_digest(range(100), range(100, 120), list(range(120, 139)) + [999])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_payload(self, run_uid: str, **overrides) -> dict:
        base = {
            "run_uid": run_uid,
            "project": "TestProj",
            "experiment": "ExpA",
            "model": "ModelA",
            "dataset": "DS",
            "dataset_version": "v1",
            "split_name": "s1",
            "split_digest": self.split_a,
            "task_type": "classification",
            "protocol_id": "p1",
            "training_budget": "epochs=10",
            "sampling_strategy": "standard",
            "seed": 42,
            "change": run_uid,
            "metrics": {"val_f1": 0.80, "val_loss": 0.40},
            "primary_metric": "val_f1",
            "higher_is_better": True,
            "status": "completed",
        }
        base.update(overrides)
        return base

    def test_split_digest_covers_all_indices(self) -> None:
        # Difference at index 139 (>50) MUST change the digest
        self.assertNotEqual(self.split_a, self.split_b)
        # Reordering within a split MUST keep digest stable
        reordered = compute_split_digest(reversed(range(100)), range(100, 120), range(120, 140))
        self.assertEqual(self.split_a, reordered)

    def test_verdict_baseline_keep_discard_tie_and_min_delta(self) -> None:
        r1, c1 = self.reg.commit_record(self._base_payload("u1", metrics={"val_f1": 0.80}))
        self.assertTrue(c1)
        self.assertEqual(r1["exp_id"], "exp_001")
        self.assertEqual(r1["verdict"], "baseline")
        self.assertEqual(r1["delta_baseline"], 0.0)

        # Higher -> keep
        r2, _ = self.reg.commit_record(
            self._base_payload("u2", parent_id="exp_001", metrics={"val_f1": 0.82})
        )
        self.assertEqual(r2["verdict"], "keep")
        self.assertAlmostEqual(r2["delta_baseline"], 0.02)
        self.assertAlmostEqual(r2["delta_parent"], 0.02)

        # Exact tie -> discard
        r3, _ = self.reg.commit_record(
            self._base_payload("u3", parent_id="exp_002", metrics={"val_f1": 0.82})
        )
        self.assertEqual(r3["verdict"], "discard")
        self.assertEqual(r3["delta_parent"], 0.0)

        # Smaller than min_delta -> discard
        r4, _ = self.reg.commit_record(
            self._base_payload("u4", parent_id="exp_002", metrics={"val_f1": 0.825}, min_delta=0.01)
        )
        self.assertEqual(r4["verdict"], "discard")

        # 0.835 - 0.825 equals min_delta, even though binary subtraction rounds up.
        r5, _ = self.reg.commit_record(
            self._base_payload("u5", parent_id="exp_002", metrics={"val_f1": 0.835}, min_delta=0.01)
        )
        self.assertEqual(r5["verdict"], "discard")

        # A genuine 0.011 gain over the best observation clears the threshold.
        r6, _ = self.reg.commit_record(
            self._base_payload("u6", parent_id="exp_002", metrics={"val_f1": 0.846}, min_delta=0.01)
        )
        self.assertEqual(r6["verdict"], "keep")

    def test_lower_is_better_and_explicit_new_baseline(self) -> None:
        r1, _ = self.reg.commit_record(
            self._base_payload("l1", primary_metric="val_loss", higher_is_better=False, metrics={"val_loss": 0.50})
        )
        self.assertEqual(r1["verdict"], "baseline")
        r2, _ = self.reg.commit_record(
            self._base_payload("l2", parent_id=r1["exp_id"], primary_metric="val_loss", higher_is_better=False, metrics={"val_loss": 0.42})
        )
        self.assertEqual(r2["verdict"], "keep")
        self.assertAlmostEqual(r2["delta_baseline"], -0.08)
        r3, _ = self.reg.commit_record(
            self._base_payload("l3", parent_id=r2["exp_id"], primary_metric="val_loss", higher_is_better=False, metrics={"val_loss": 0.42})
        )
        self.assertEqual(r3["verdict"], "discard")

        # Explicit baseline resets round
        r4, _ = self.reg.commit_record(
            self._base_payload("l4", primary_metric="val_loss", higher_is_better=False, metrics={"val_loss": 0.60}),
            is_baseline=True,
        )
        self.assertEqual(r4["verdict"], "baseline")
        self.assertEqual(r4["baseline_id"], r4["exp_id"])

    def test_invalid_nan_inf_missing_and_failed_excluded(self) -> None:
        r1, _ = self.reg.commit_record(self._base_payload("ok1", metrics={"val_f1": 0.80}))
        r_nan, _ = self.reg.commit_record(
            self._base_payload("nan1", metrics={"val_f1": math.nan})
        )
        r_inf, _ = self.reg.commit_record(
            self._base_payload("inf1", metrics={"val_f1": math.inf})
        )
        r_miss, _ = self.reg.commit_record(
            self._base_payload("miss1", metrics={"val_loss": 0.2})
        )
        r_fail, _ = self.reg.commit_record(
            self._base_payload("fail1", status="failed", error_type="RuntimeError", error_message="OOM")
        )
        for bad in (r_nan, r_inf, r_miss):
            self.assertEqual(bad["status"], "invalid")
            self.assertIsNone(bad["verdict"])
        self.assertEqual(r_fail["status"], "failed")
        self.assertIsNone(r_fail["verdict"])

        # Next valid run still compares against exp_001
        r2, _ = self.reg.commit_record(self._base_payload("ok2", metrics={"val_f1": 0.81}))
        self.assertEqual(r2["verdict"], "keep")
        self.assertEqual(r2["baseline_id"], r1["exp_id"])

    def test_comparability_dimensions_isolate_groups(self) -> None:
        r1, _ = self.reg.commit_record(self._base_payload("g1"))
        diffs = [
            {"dataset": "DS2"},
            {"dataset_version": "v2"},
            {"split_digest": self.split_b},
            {"task_type": "regression"},
            {"protocol_id": "p2"},
            {"training_budget": "epochs=20"},
            {"sampling_strategy": "oversample"},
            {"seed": 99},
            {"primary_metric": "val_acc", "metrics": {"val_acc": 0.80}},
        ]
        for idx, diff in enumerate(diffs):
            rec, _ = self.reg.commit_record(self._base_payload(f"gd_{idx}", **diff))
            self.assertNotEqual(rec["group_key"], r1["group_key"], f"Dimension {diff} failed to split group")
            self.assertEqual(rec["verdict"], "baseline")

    def test_ablation_retention_does_not_alter_verdict(self) -> None:
        self.reg.commit_record(self._base_payload("ab1", metrics={"val_f1": 0.85}))
        ab2, _ = self.reg.commit_record(
            self._base_payload(
                "ab2",
                parent_id="exp_001",
                metrics={"val_f1": 0.80},
                is_ablation=True,
                retention_reason="Paper Table 3",
            )
        )
        self.assertEqual(ab2["verdict"], "discard")
        self.assertTrue(ab2["retain_checkpoint"])
        self.assertTrue(ab2["protected"])
        self.assertEqual(ab2["retention_reason"], "Paper Table 3")

    def test_idempotent_run_uid_and_non_destructive_amendment(self) -> None:
        r1, c1 = self.reg.commit_record(self._base_payload("idem_1", metrics={"val_f1": 0.81}))
        r1_dup, c2 = self.reg.commit_record(self._base_payload("idem_1", metrics={"val_f1": 0.99}))
        self.assertTrue(c1)
        self.assertFalse(c2)
        self.assertEqual(r1["exp_id"], r1_dup["exp_id"])
        self.assertEqual(len(self.reg.load_raw_records()), 1)

        raw_before = self.reg.ledger_file.read_text(encoding="utf-8")
        self.reg.add_amendment(r1["exp_id"], {"analysis": "Stable convergence", "exp_id": "exp_999"}, reason="post-hoc")
        raw_after = self.reg.ledger_file.read_text(encoding="utf-8")
        self.assertEqual(raw_before, raw_after)  # Original JSONL untouched!

        effective = self.reg.get_record(exp_id=r1["exp_id"])
        self.assertIsNotNone(effective)
        self.assertEqual(effective["exp_id"], "exp_001")  # Immutable field preserved
        self.assertEqual(effective["analysis"], "Stable convergence")

    def test_parent_validation_and_multiseed_summary(self) -> None:
        with self.assertRaises(ValueError):
            self.reg.commit_record(self._base_payload("bad_p", parent_id="exp_999"))

        s1, _ = self.reg.commit_record(self._base_payload("s1", seed=1, metrics={"val_f1": 0.80}))
        s2, _ = self.reg.commit_record(self._base_payload("s2", seed=2, metrics={"val_f1": 0.82}))
        s3, _ = self.reg.commit_record(self._base_payload("s3", seed=3, metrics={"val_f1": 0.84}))
        ms, created = self.reg.aggregate_multiseed(
            [s1["exp_id"], s2["exp_id"], s3["exp_id"]],
            change="3-seed summary",
        )
        self.assertTrue(created)
        self.assertTrue(ms["is_multiseed_summary"])
        self.assertAlmostEqual(ms["metrics"]["val_f1"], 0.82)
        self.assertAlmostEqual(ms["seed_summary"]["val_f1"]["std"], 0.02)
        self.assertEqual(ms["seed_summary"]["val_f1"]["n_valid"], 3)


if __name__ == "__main__":
    unittest.main()
