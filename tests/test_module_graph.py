"""End-to-end graph, fairness and module recommendation tests."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.demo_module_graph import demo
from experiment_manager.query import ExperimentQuery
from experiment_manager.tracker import ExperimentTracker, rebuild_dashboards


class ModuleGraphTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ws = Path(temp.name)
        self.query = ExperimentQuery(self.ws)
        self.reg = self.query.registry

    def add(self, modules, score, *, baseline=False, **extra):
        payload = dict(model="M", modules=modules, split_digest="fixed", primary_metric="val",
                       metrics={"val": score}, seed=42)
        payload.update(extra)
        return self.reg.commit_record(payload, is_baseline=baseline)[0]

    def test_two_round_demo_rebuild_and_cli(self):
        first, graph = demo(self.ws)
        self.assertEqual(first["best_id"], "exp_002")
        self.assertEqual([r["modules"] for r in first["recommendations"]], [["A", "B"], ["A", "C"]])
        self.assertEqual(graph["best_id"], "exp_005")
        self.assertEqual(len(graph["edges"]), 7)
        self.assertEqual({e["from_id"]: e["gain_add"] for e in graph["edges"] if e["to_id"] == "exp_005"},
                         {"exp_002": 0.03, "exp_003": 0.05})
        self.assertEqual(graph["nodes"][-1]["verdict"], "discard")
        self.assertEqual(graph["recommendations"][0]["evidence"],
                         [{"from_id": "exp_002", "to_id": "exp_006", "gain": 0.01}])
        self.assertEqual(graph["recommendations"][0]["modules"], ["A", "B", "C"])
        original = self.reg.ledger_file.read_bytes()
        lb, tree = rebuild_dashboards(self.ws)
        self.assertIn("A+B", lb.read_text(encoding="utf-8"))
        markdown = tree.read_text(encoding="utf-8")
        self.assertIn("exp_002 --> exp_005", markdown)
        self.assertIn('exp_003 -->|"+A  +0.05"| exp_005', markdown)
        out = subprocess.check_output([sys.executable, "-B", ROOT / "scripts/query_experiments.py",
                                       "--workspace", self.ws, "--graph", "exp_003", "--json"], cwd=self.ws)
        self.assertEqual(json.loads(out), graph)
        self.assertEqual(original, self.reg.ledger_file.read_bytes())

    def test_reverse_ablation_lower_is_better_and_late_control(self):
        self.add(["B", "A"], 0.5, higher_is_better=False)
        self.add(["B"], 0.4, parent_id="exp_001", higher_is_better=False)
        self.add(["A"], 0.3, parent_id="exp_001", higher_is_better=False)
        graph = self.query.graph("exp_001")
        self.assertEqual(graph["nodes"][0]["modules"], ["A", "B"])
        self.assertEqual(len(graph["edges"]), 2)
        self.assertEqual(graph["edges"][0]["gain_remove"], 0.1)
        rec = graph["recommendations"][0]
        self.assertEqual((rec["operation"], rec["module"], rec["modules"]), ("remove", "A", []))
        self.add([], 0.3, higher_is_better=False)
        graph = self.query.graph("exp_001")
        self.assertEqual(len(graph["edges"]), 4)
        self.assertEqual(graph["best_id"], "exp_003")
        self.assertEqual(graph["recommendations"], [])

    def test_exact_group_and_baseline_isolation(self):
        self.add([], 0.3)
        for extra in (dict(model="M2"), dict(split_digest="different"), dict(seed=50),
                      dict(protocol_id="new"), dict(custom_group="lr2"),
                      dict(parameter_count=102, parameter_range=(100, 105))):
            other = self.add(["A"], 0.7, parent_id="exp_001", **extra)
            self.assertIsNone(other["delta_parent"])
            cmp = self.query.compare(["exp_001", other["exp_id"]])
            self.assertFalse(cmp["comparable"])
            self.assertIsNone(cmp["metric_comparison"]["val"][other["exp_id"]]["delta_vs_first"])
        reset = self.add(["A"], 0.6, baseline=True)
        self.add(["A", "B"], 0.8)
        self.assertEqual(self.query.graph("exp_001")["edges"], [])
        self.assertEqual(len(self.query.graph(reset["exp_id"])["edges"]), 1)
        self.assertFalse(self.query.compare(["exp_001", reset["exp_id"]])["comparable"])
        legacy = self.add(None, 0.99)
        self.assertNotIn("modules", legacy)
        with self.assertRaises(ValueError):
            self.query.graph(legacy["exp_id"])

    def test_invalid_metadata_rejected_before_training(self):
        for fields in (dict(modules=["A", "A"]), dict(modules="A"), dict(modules=["A+B"]),
                       dict(modules=[], split_digest="unspecified"), dict(modules=[], parameter_count=10),
                       dict(modules=["A"], parameter_count=99, parameter_range=[100, 110])):
            with self.assertRaises(ValueError):
                ExperimentTracker(workspace_root=self.ws, **{"split_digest": "split", **fields})
        self.assertFalse(self.reg.ledger_file.exists())

    def test_failed_invalid_and_repeat_not_proposed(self):
        self.add([], 0.5)
        self.add(["A"], 0.8)
        self.add(["B"], 0.7)
        self.add(["C"], 0.6)
        self.add(["A", "B"], 1.0, status="failed")
        self.add(["A", "C"], float("nan"))
        self.add(["A"], 0.75)
        graph = self.query.graph("exp_005")
        self.assertEqual(len(graph["nodes"]), 5)
        self.assertEqual(len(graph["edges"]), 4)
        self.assertEqual(graph["best_id"], "exp_002")
        self.assertEqual([r["status"] for r in graph["excluded"]], ["failed", "invalid"])
        self.assertEqual(graph["recommendations"], [])

    def test_summary_requires_identical_architecture(self):
        self.add(["A"], 0.70)
        self.add(["A"], 0.74, seed=43)
        self.add(["B"], 0.81, seed=43)
        summary, _ = self.reg.aggregate_multiseed(["exp_001", "exp_002"])
        self.assertEqual(summary["modules"], ["A"])
        self.assertAlmostEqual(self.query.graph(summary["exp_id"])["nodes"][0]["score"], 0.72)
        with self.assertRaisesRegex(ValueError, "modules"):
            self.reg.aggregate_multiseed(["exp_001", "exp_003"])

    def test_exact_threshold_and_nearest_context(self):
        self.add([], 0.80, min_delta=0.03)
        self.add(["A"], 0.85, min_delta=0.03)
        self.add(["B"], 0.83, min_delta=0.03)
        self.assertEqual(self.query.graph("exp_001")["recommendations"], [])
        ab = self.add(["A", "B"], 0.88, min_delta=0.03)
        self.assertEqual(ab["verdict"], "discard")
        self.add(["C"], 0.86)
        self.assertEqual(self.query.graph("exp_001")["recommendations"][0]["module"], "C")
        self.add(["A", "C"], 0.84)
        # The closer A -> AC contrast is negative even though adding C alone helped.
        self.assertEqual(self.query.graph("exp_001")["recommendations"], [])

    def test_revoked_baseline_stays_a_round_boundary(self):
        self.add([], 0.91)
        self.add(["A"], 0.80, baseline=True)
        self.add(["A", "B"], 0.93)
        self.reg.add_amendment("exp_002", {"status": "invalid"})
        self.assertEqual(self.query.best(), [])
        self.assertEqual(len(self.query.graph("exp_001")["nodes"]), 1)
        with self.assertRaises(ValueError):
            self.query.graph("exp_003")
        fresh = self.add([], 0.76)
        self.assertEqual(fresh["verdict"], "baseline")
        self.assertEqual(self.query.best()[0]["baseline_id"], fresh["exp_id"])
