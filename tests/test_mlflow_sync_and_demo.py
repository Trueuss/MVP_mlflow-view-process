"""Integration tests for pure-stdlib REST v2.0 MLflow backend, offline backfill, and idempotency."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp_logger import ExperimentTracker
from experiment_manager.mlflow_backend import MLflowBackend
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.utils import is_safe_artifact
from experiment_manager.workspace import find_mlflow_command

MLFLOW_CMD = find_mlflow_command(ROOT)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(uri: str, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{uri}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


class TestArtifactSafety(unittest.TestCase):
    def test_blocks_weights_and_sensitive_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for fname in ("best_model.pt", "weights.pth", "m.ckpt", ".env", "patient_list.csv", "secret_key.txt"):
                p = d / fname
                p.write_text("dummy", encoding="utf-8")
                ok, _ = is_safe_artifact(p)
                self.assertFalse(ok, f"Should block {fname}")
            safe = d / "result.json"
            safe.write_text('{"ok": true}', encoding="utf-8")
            ok, reason = is_safe_artifact(safe)
            self.assertTrue(ok, reason)


@unittest.skipUnless(MLFLOW_CMD is not None, "mlflow server command not found dynamically")
class TestMLflowLiveIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if os.name == "nt":
            import psutil  # Verify the cleanup dependency before starting any processes.
            cls._psutil = psutil
        cls._srv_tmp = tempfile.TemporaryDirectory(prefix="mvp-mlflow-test-")
        cls.addClassCleanup(cls._cleanup_storage)
        storage = Path(cls._srv_tmp.name)
        (storage / "configs").mkdir()
        (storage / "configs/tracking.yaml").write_text(
            "evaluation_required: true\nworkspace: {layout: compact}\n", encoding="utf-8")
        cls._log_path = storage / "server.log"
        cls.port = _find_free_port()
        cls.uri = f"http://127.0.0.1:{cls.port}"

        env = dict(os.environ)
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        args = [sys.executable, "-B", "-m", "experiment_manager", "ui", "--workspace", str(storage),
                "--mlflow-exe", MLFLOW_CMD[0], "--port", str(cls.port)]
        cls._log_fh = cls._log_path.open("w+", encoding="utf-8", errors="replace")
        cls.addClassCleanup(cls._log_fh.close)
        cls._proc = subprocess.Popen(
            args,
            cwd=ROOT,
            start_new_session=os.name != "nt",
            env=env,
            stdout=cls._log_fh,
            stderr=subprocess.STDOUT,
            text=True,
        )
        cls.addClassCleanup(cls._stop_server)
        if not _wait_health(cls.uri, timeout=30.0):
            log_text = ""
            try:
                log_text = cls._log_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
            raise RuntimeError(f"MLflow server failed to start:\n{log_text}")

    @classmethod
    def _stop_server(cls) -> None:
        # The CLI starts a worker which also holds SQLite and log handles.
        proc = cls._proc
        if os.name == "nt":
            if proc.poll() is None:
                psutil = cls._psutil
                children = psutil.Process(proc.pid).children(recursive=True)
                proc.terminate()
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        continue
                _, alive = psutil.wait_procs(children, timeout=10)
                if alive:
                    raise RuntimeError(f"MLflow workers still running: {alive}")
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with socket.socket() as sock:
                sock.settimeout(0.2)
                if sock.connect_ex(("127.0.0.1", cls.port)) != 0:
                    return
            time.sleep(0.1)
        raise RuntimeError(f"MLflow test worker still listening on {cls.port}")

    @classmethod
    def _cleanup_storage(cls) -> None:
        tmp = cls._srv_tmp
        for attempt in range(10):
            try:
                tmp.cleanup()
                if not Path(tmp.name).exists():
                    return
            except OSError:
                if attempt == 9:
                    raise
            time.sleep(0.2)
        raise RuntimeError(f"MLflow test directory still exists: {tmp.name}")

    def test_online_rest_and_batch_offline_backfill_idempotency(self) -> None:
        storage = Path(self._srv_tmp.name)
        self.assertTrue((storage / ".research/mlflow/mlflow.db").is_file())
        self.assertTrue((storage / ".research/mlflow/artifacts").is_dir())
        self.assertFalse((storage / "mlflow_storage").exists())
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            reg = ExperimentRegistry(workspace_root=ws)
            backend = MLflowBackend(tracking_uri=self.uri, workspace_root=ws)
            self.assertEqual(backend.mode, "rest")

            # 1) Online run using pure-stdlib REST client
            with ExperimentTracker(
                project="LiveTest",
                experiment="Online-REST",
                model_name="RestModel",
                dataset="DS",
                change="online rest baseline",
                modules=[], split_digest="online-split",
                primary_metric="val_f1",
                config={"lr": 1e-3, "epochs": 3, "token": "SECRET_TOK"},
                run_uid="live_rest_001",
                workspace_root=ws,
                tracking_uri=self.uri,
                quiet=True,
            ) as tr:
                ckpt = tr.run_dir / "best_model.pt"
                ckpt.write_bytes(b"SHOULD_NOT_UPLOAD")
                for ep in range(3):
                    tr.log_metrics({"train_loss": 0.9 - 0.1 * ep, "val_f1": 0.7 + 0.05 * ep}, step=ep)
                self.assertFalse(tr.log_artifact(ckpt))
                r1 = tr.finish(checkpoint_path=ckpt)

            self.assertEqual(r1["sync_status"], "synced")
            self.assertTrue(r1["mlflow_run_id"])
            self.assertEqual(backend.get_run(r1["mlflow_run_id"])["tags"]["modules"], "[]")
            self.assertEqual(backend.get_logged_metric_steps(r1["mlflow_run_id"], "val_f1"), {0, 1, 2})
            art_names = backend.list_artifact_names(r1["mlflow_run_id"])
            self.assertIn("result.json", art_names)
            self.assertNotIn("best_model.pt", art_names)

            # 2) Two offline runs -> pending_sync -> single batch backfill
            for idx in (2, 3):
                with ExperimentTracker(
                    project="LiveTest",
                    experiment="Offline-Backfill",
                    model_name="OffModel",
                    dataset="DS",
                    change=f"offline run {idx}",
                    modules=["A"], split_digest="offline-split",
                    primary_metric="val_f1",
                    config={"lr": 5e-4, "epochs": 4},
                    run_uid=f"live_offline_00{idx}",
                    workspace_root=ws,
                    tracking_uri="http://127.0.0.1:59998",
                    quiet=True,
                ) as tr_off:
                    for ep in range(4):
                        tr_off.log_metrics({"train_loss": 1.0 - 0.15 * ep, "val_f1": 0.6 + 0.08 * ep}, step=ep)
                    rec = tr_off.finish()
                    self.assertEqual(rec["sync_status"], "pending_sync")

            res1 = backend.sync_all_pending(reg)
            self.assertTrue(res1["ok"], res1)
            self.assertEqual(res1["synced_count"], 2)

            r2_after = reg.get_record(run_uid="live_offline_002")
            self.assertIsNotNone(r2_after)
            self.assertEqual(r2_after["sync_status"], "synced")
            mid = r2_after["mlflow_run_id"]
            self.assertEqual(backend.get_run(mid)["tags"]["modules"], '["A"]')
            self.assertEqual(backend.get_logged_metric_steps(mid, "val_f1"), {0, 1, 2, 3})

            # Sync state MUST NOT pollute experiments_amendments.jsonl!
            self.assertEqual(len(reg.load_amendments()), 0)

            # Re-sync ALL must be a strict no-op
            res2 = backend.sync_all_pending(reg)
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["synced_count"], 0)
            self.assertEqual(res2["skipped_count"], 3)
            self.assertEqual(len(reg.load_amendments()), 0)

            # Single-run re-sync reuses same mlflow_run_id cleanly
            res3 = backend.sync_all_pending(reg, run_uid="live_offline_002")
            self.assertTrue(res3["ok"])
            self.assertEqual(res3["synced"][0]["action"], "updated")
            self.assertEqual(res3["synced"][0]["mlflow_run_id"], mid)
            self.assertEqual(len(reg.load_amendments()), 0)


if __name__ == "__main__":
    unittest.main()
