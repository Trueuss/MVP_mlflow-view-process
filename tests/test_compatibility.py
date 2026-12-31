"""Historical ledgers must survive inspection, analysis and continued training."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import yaml

from experiment_manager import ExperimentRegistry, ExperimentQuery, ExperimentTracker, __version__, rebuild_dashboards
from experiment_manager.cli import main
from experiment_manager.compatibility import inspect_workspace
from experiment_manager.evaluation_protocol import Protocol
from experiment_manager.versions import FORMATS


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


class HistoryTests(unittest.TestCase):
    def workspace(self, tag="0_4"):
        folder = tempfile.TemporaryDirectory(prefix="research-history-")
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        source = Path(__file__).parent / "fixtures" / f"workspace_v{tag}.json"
        fixture = json.loads(source.read_text(encoding="utf-8"))
        for rel, content in fixture["files"].items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        (root / "data").mkdir()
        (root / "AGENTS.md").write_text("Local project rules must survive", encoding="utf-8")
        return root

    def cli(self, root, *args, code=0):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["--workspace", str(root), *args, "--json"])
        self.assertEqual(result, code, output.getvalue())
        return json.loads(output.getvalue())

    def tracker(self, root):
        return ExperimentTracker(
            workspace_root=root, project="Fixture", model_name="my_model", seed=42, modules=["A", "B"],
            resources={"parameter_count": 10000}, parent_id="exp_002", primary_metric="val_accuracy",
            config={"epochs": 2, "batch_size": 32, "optimizer": "AdamW", "lr": 0.001},
            enable_mlflow=False, enable_system_metrics=False, quiet=True)

    def test_release_fixtures_read_only_and_append(self):
        for tag, layout in (("0_3", "legacy"), ("0_4", "compact")):
            with self.subTest(tag=tag):
                root = self.workspace(tag)
                reg = ExperimentRegistry(root)
                initial = snapshot(root)
                raw = reg.load_raw_records()
                with patch("socket.socket.connect", side_effect=AssertionError("offline inspection")):
                    for command in (("version",), ("update", "--check"), ("update", "--dry-run"), ("agent-guide",)):
                        report = self.cli(root, *command)
                        self.assertTrue(report["compatible"] and report["read_only"])
                        self.assertEqual(report["framework_version"], __version__)
                        self.assertEqual(report["layout"], layout)
                        self.assertEqual(report["records"], 2)
                        self.assertEqual(report["pending_sync"], 2)
                        self.assertEqual(report["protocol_status"], "frozen")
                        self.assertTrue(report["legacy_fingerprint"])
                        self.assertEqual(report["evaluation_version"], 1)
                        self.assertEqual(set(report["inferred_fields"]), set(FORMATS))
                self.assertIn("research eval validate", report["guide"])
                self.assertIn("graph", report["commands"])
                self.assertEqual(snapshot(root), initial)
                self.assertEqual(ExperimentQuery(root).graph("exp_001")["best_id"], "exp_002")
                self.assertEqual(reg.load_records()[1]["analysis"], "synthetic")
                self.assertEqual([row["verdict"] for row in raw], ["baseline", "keep"])
                self.assertEqual([row["metrics"]["val_accuracy"] for row in raw], [0.75, 1.0])
                self.assertTrue(raw[0]["checkpoint_path"].endswith("/best.pt"))
                rebuild_dashboards(root)
                self.assertEqual(reg.ledger_file.read_bytes(), initial[reg.ledger_file.relative_to(root)])
                with self.tracker(root) as tracker:
                    tracker.log_predictions([1, 0], [1, 0], step=0)
                    row = tracker.finish()
                self.assertEqual((row["exp_id"], row["verdict"]), ("exp_003", "discard"))
                self.assertEqual(row["group_key"], raw[0]["group_key"])
                self.assertEqual(row["baseline_id"], "exp_001")
                self.assertEqual(row["framework_version"], __version__)
                self.assertEqual(row["schema_version"], 1)
                self.assertEqual(reg.load_raw_records()[:2], raw)
                self.assertFalse(reg.commit_record(row)[1])
                self.assertEqual(len(reg.load_raw_records()), 3)
                self.assertTrue(inspect_workspace(root)["ok"])
                for rel, content in initial.items():
                    if content is None or root / rel == reg.sync_state_file:
                        continue
                    current = (root / rel).read_bytes()
                    if root / rel == reg.ledger_file:
                        self.assertTrue(current.startswith(content))
                    else:
                        self.assertEqual(current, content, rel)

    def test_unknown_workspace_and_schema_versions(self):
        for key, value in (("schema_version", 99), ("workspace_version", -1), ("schema_version", True)):
            with self.subTest(key=key, value=value):
                root = self.workspace()
                path = root / "configs/tracking.yaml"
                cfg = yaml.safe_load(path.read_text())
                cfg[key] = value
                path.write_text(yaml.safe_dump(cfg))
                before = snapshot(root)
                report = self.cli(root, "update", "--dry-run", code=1)
                self.assertIn(key, report["errors"][0])
                self.assertEqual(report["changes"], [])
                with self.assertRaises(ValueError):
                    self.tracker(root).start()
                self.assertEqual(snapshot(root), before)

    def test_invalid_ledger_or_sync_state_cannot_be_overwritten(self):
        for bad in ("future", "duplicate", "not_object", "truncated", "sync"):
            with self.subTest(bad=bad):
                root = self.workspace()
                reg = ExperimentRegistry(root)
                rows = reg.load_raw_records()
                if bad == "future":
                    rows[1]["schema_version"] = 999
                    reg.ledger_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
                elif bad == "sync":
                    reg.sync_state_file.write_text("{")
                else:
                    with reg.ledger_file.open("a", encoding="utf-8") as f:
                        f.write({"duplicate": json.dumps(rows[0]), "not_object": "[]", "truncated": "{"}[bad])
                before = snapshot(root)
                self.assertFalse(self.cli(root, "update", "--check", code=1)["compatible"])
                with self.assertRaises(ValueError):
                    self.tracker(root).start()
                self.assertEqual(snapshot(root), before)

    def test_old_protocol_drift_and_unknown_evaluator_block(self):
        for field in ("code", "approval", "snapshot", "evaluation_version", "spec", "evidence"):
            with self.subTest(field=field):
                root = self.workspace()
                protocol = Protocol(root)
                if field == "spec":
                    path = protocol.folder / "protocol_v1.yaml"
                    spec = yaml.safe_load(path.read_text())
                    spec["statistics"]["min_delta"] = 0.2
                    path.write_text(yaml.safe_dump(spec))
                elif field == "evidence":
                    (root / protocol.entry["candidates"]["42"]["result_path"]).write_text("{}")
                else:
                    if field == "code":
                        protocol.entry["hashes"]["@tracker.py"] = "unknown"
                    elif field == "snapshot":
                        protocol.entry["snapshot"]["statistics"]["min_delta"] = 0.3
                    else:
                        protocol.entry[field] = 99
                    protocol.path.write_text(json.dumps(protocol.state))
                before = snapshot(root)
                report = self.cli(root, "agent-guide", code=1)
                self.assertTrue(report["errors"])
                self.assertIn("停止写入", report["next_step"])
                with self.assertRaises(ValueError):
                    self.tracker(root).start()
                self.assertEqual(snapshot(root), before)

    def test_mismatched_baseline_and_invalid_amendments_block_writes(self):
        for change in ("score", "missing_metric", "orphan", "schema"):
            with self.subTest(change=change):
                root = self.workspace()
                reg = ExperimentRegistry(root)
                if change in ("score", "missing_metric"):
                    rows = reg.load_raw_records()
                    rows[0]["metrics"] = {"val_accuracy": 0.8} if change == "score" else {}
                    reg.ledger_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
                else:
                    amend, = reg.load_amendments()
                    amend.update({"target_exp_id": "exp_999"} if change == "orphan" else {"schema_version": 2})
                    reg.amendments_file.write_text(json.dumps(amend), encoding="utf-8")
                before = snapshot(root)
                report = self.cli(root, "update", "--check", code=1)
                self.assertFalse(report["compatible"])
                with self.assertRaises(ValueError):
                    self.tracker(root).start()
                self.assertEqual(snapshot(root), before)

    def test_missing_optional_fields_are_not_invented(self):
        root = self.workspace("0_3")
        reg = ExperimentRegistry(root)
        rows = reg.load_raw_records()
        for row in rows:
            row.pop("modules")
        reg.ledger_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        before = snapshot(root)
        self.assertEqual(self.cli(root, "version")["missing_modules"], 2)
        self.assertEqual(self.cli(root, "best")[0]["best"]["exp_id"], "exp_002")
        self.assertEqual(snapshot(root), before)
