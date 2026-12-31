"""Tests for fixed workspace directory contract, multi-model registry, run_model.py, and doctor.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp_logger import ExperimentTracker
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.workspace import check_workspace_structure, resolve_model_spec


def _init_minimal_workspace(ws: Path) -> None:
    for d in ("configs", "data/splits", "models", "runs", "mlflow_storage", "scripts", "examples", "tests", "docs", "experiment_manager"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    (ws / "experiments.jsonl").write_text("", encoding="utf-8")


class TestWorkspaceAndModels(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name)
        _init_minimal_workspace(self.ws)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unauthorized_top_dir_and_ghost_model_dir_detected(self) -> None:
        # Clean workspace passes
        clean = check_workspace_structure(self.ws)
        self.assertTrue(clean["ok"], clean)

        # Register one valid model
        model_dir = self.ws / "models" / "model_a"
        model_dir.mkdir(parents=True)
        (model_dir / "train.py").write_text("print('ok')\n", encoding="utf-8")
        (self.ws / "configs" / "models.yaml").write_text(
            "models:\n"
            "  model_a:\n"
            "    code_dir: models/model_a\n"
            "    entrypoint: models/model_a/train.py\n"
            "    env: default\n"
            "    role: proposed\n"
            "    modifiable: true\n",
            encoding="utf-8",
        )
        ok_after_reg = check_workspace_structure(self.ws)
        self.assertTrue(ok_after_reg["ok"], ok_after_reg)

        # Add unauthorized top-level directory and shadow copy under models/
        (self.ws / "rogue_outputs").mkdir()
        (self.ws / "models" / "model_a_v2").mkdir()
        bad = check_workspace_structure(self.ws)
        self.assertFalse(bad["ok"])
        self.assertIn("rogue_outputs", bad["unauthorized_top_dirs"])
        self.assertIn("models/model_a_v2", bad["ghost_model_dirs"])

        # doctor.py --json --strict flags violations and exits 1
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "doctor.py"), "--workspace", str(self.ws), "--json", "--strict"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 1)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("rogue_outputs", payload["structure"]["unauthorized_top_dirs"])

    def test_strict_model_registration_and_compact_protocol_kwargs(self) -> None:
        model_dir = self.ws / "models" / "net_alpha"
        model_dir.mkdir(parents=True)
        (model_dir / "train.py").write_text("pass\n", encoding="utf-8")
        (self.ws / "configs" / "models.yaml").write_text(
            "models:\n"
            "  net_alpha:\n"
            "    code_dir: models/net_alpha\n"
            "    entrypoint: models/net_alpha/train.py\n"
            "    env: default\n",
            encoding="utf-8",
        )

        # Unregistered model blocked in strict mode
        with self.assertRaises(ValueError):
            ExperimentTracker(
                project="P",
                model_name="wild_copy_v2",
                workspace_root=self.ws,
                enable_mlflow=False,
                quiet=True,
            )

        # Registered model succeeds with compact protocol & retention dicts
        with ExperimentTracker(
            project="P",
            experiment="E",
            model_name="net_alpha",
            change="compact kwargs test",
            config={"epochs": 2, "lr": 1e-3, "seed": 42},
            protocol={
                "dataset": "DS1",
                "dataset_version": "v2",
                "split_name": "s1",
                "split_digest": "abcd1234",
                "task_type": "classification",
                "protocol_id": "proto_compact",
                "primary_metric": "val_f1",
                "higher_is_better": True,
            },
            retention={"is_ablation": True, "retention_reason": "compact ablation"},
            workspace_root=self.ws,
            enable_mlflow=False,
            quiet=True,
        ) as tr:
            tr.log_metrics({"val_f1": 0.88}, step=0)
            rec = tr.finish()

        self.assertEqual(rec["model"], "net_alpha")
        self.assertEqual(rec["protocol_id"], "proto_compact")
        self.assertEqual(rec["dataset_version"], "v2")
        self.assertTrue(rec["is_ablation"])
        self.assertTrue(rec["retain_checkpoint"])
        self.assertEqual(rec["retention_reason"], "compact ablation")

    def test_run_model_launcher_with_env_local_mapping(self) -> None:
        model_dir = self.ws / "models" / "toy_model"
        model_dir.mkdir(parents=True)
        train_py = model_dir / "train.py"
        train_py.write_text(
            "import os\n"
            "from exp_logger import ExperimentTracker\n"
            "assert os.environ.get('EXP_MODEL_ID') == 'toy_model'\n"
            "with ExperimentTracker(project='Multi', experiment='Bench', change='via run_model', "
            "primary_metric='val_f1', enable_mlflow=False, quiet=True) as tr:\n"
            "    tr.log_metrics({'val_f1': 0.91}, step=0)\n"
            "    tr.finish()\n",
            encoding="utf-8",
        )
        (self.ws / "configs" / "models.yaml").write_text(
            "models:\n"
            "  toy_model:\n"
            "    code_dir: models/toy_model\n"
            "    entrypoint: models/toy_model/train.py\n"
            "    env: custom_env\n"
            "    role: competitor\n"
            "    modifiable: false\n",
            encoding="utf-8",
        )
        py_posix = Path(sys.executable).as_posix()
        (self.ws / "configs" / "env.local.yaml").write_text(
            f"envs:\n  custom_env: \"{py_posix}\"\n",
            encoding="utf-8",
        )

        # Resolve spec checks containment and executable path
        spec = resolve_model_spec("toy_model", workspace_root=self.ws)
        self.assertEqual(spec["model_id"], "toy_model")
        self.assertEqual(spec["role"], "competitor")
        self.assertFalse(spec["modifiable"])

        # Simulate an old full checkout. The external launcher must supply its own recorder.
        (self.ws / "exp_logger.py").write_text("raise RuntimeError('wrong recorder')")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        invalid = self.ws / "configs" / "missing_parent.yaml"
        invalid.write_text("parent_id: exp_999")
        preview = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_model.py"), "--workspace", str(self.ws),
             "--model", "toy_model", "--config", str(invalid), "--dry-run"],
            capture_output=True, env=env,
        )
        self.assertNotEqual(preview.returncode, 0)
        self.assertIn(b"Parent experiment does not exist: exp_999", preview.stderr)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_model.py"), "--workspace", str(self.ws), "--model", "toy_model"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}")

        records = ExperimentRegistry(workspace_root=self.ws).load_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["model"], "toy_model")
        self.assertAlmostEqual(records[0]["metrics"]["val_f1"], 0.91)

    def test_resolve_model_rejects_outside_models_dir(self) -> None:
        outside_dir = self.ws / "scripts"
        (outside_dir / "bad.py").write_text("pass\n", encoding="utf-8")
        (self.ws / "configs" / "models.yaml").write_text(
            "models:\n"
            "  bad_model:\n"
            "    code_dir: scripts\n"
            "    entrypoint: scripts/bad.py\n"
            "    env: default\n",
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            resolve_model_spec("bad_model", workspace_root=self.ws)


if __name__ == "__main__":
    unittest.main()
