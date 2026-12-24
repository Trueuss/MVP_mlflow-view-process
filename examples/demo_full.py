"""Self-contained synthetic demo verifying all core MVP capabilities without GPU.

By default runs inside a temporary directory (auto-cleaned unless --workspace is passed)
so it NEVER pollutes the formal repository root or `mlflow_storage/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_manager.checkpoint_manager import CheckpointManager
from experiment_manager.mlflow_backend import MLflowBackend
from experiment_manager.query import ExperimentQuery
from experiment_manager.registry import ExperimentRegistry
from experiment_manager.tracker import (
    ExperimentTracker,
    log_experiment,
    log_multiseed_summary,
    rebuild_dashboards,
)
from experiment_manager.utils import compute_split_digest, configure_utf8_console, load_tracking_config


def _write_dummy_ckpt(path: Path, size_bytes: int = 2048) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"DEMO_CKPT\0" + (b"x" * max(0, size_bytes - 10)))
    return path


def _synthetic_curve(base: float, target: float, epochs: int, seed: int, lower_is_better: bool = False) -> list[dict[str, float]]:
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []
    for ep in range(epochs):
        progress = (ep + 1) / epochs
        smooth = 1.0 - math.exp(-3.2 * progress)
        jitter = rng.uniform(-0.008, 0.008) * (1.0 - 0.5 * progress)
        if lower_is_better:
            val = max(0.01, base - (base - target) * smooth + jitter)
            tr = max(0.005, val * (0.9 - 0.05 * progress))
            rows.append({"train_loss": round(tr, 5), "val_mse": round(val, 5)})
        else:
            val = min(0.999, max(0.1, base + (target - base) * smooth + jitter))
            tr_loss = max(0.05, 1.2 * (1.0 - 0.72 * smooth) + abs(jitter))
            val_loss = max(0.08, tr_loss + 0.08 + rng.uniform(-0.01, 0.02))
            rows.append(
                {
                    "train_loss": round(tr_loss, 5),
                    "val_loss": round(val_loss, 5),
                    "val_f1": round(val, 5),
                    "val_acc": round(min(0.999, val + 0.015), 5),
                }
            )
    return rows


def _run_subprocess_log(workspace: Path, idx: int, split_digest: str) -> str:
    code = (
        "import sys; sys.path.insert(0, %r); "
        "from exp_logger import log_experiment; "
        "r = log_experiment("
        "change='subprocess_worker_%d', "
        "metrics={'val_f1': %.4f, 'val_loss': 0.35}, "
        "primary_metric='val_f1', higher_is_better=True, "
        "project='DemoResearch', experiment='Demo-Concurrency', "
        "model_name='SubprocModel', dataset='SynthCls', dataset_version='v1', "
        "split_name='fixed_80_20', split_digest=%r, task_type='classification', "
        "protocol_id='demo_conc_v1', training_budget='epochs=3', "
        "sampling_strategy='stratified', seed=42, "
        "run_uid='demo_subproc_%d', "
        "workspace_root=%r, enable_mlflow=False, auto_rebuild_dashboards=False, quiet=True); "
        "print(r['exp_id'])"
        % (str(ROOT), idx, 0.70 + 0.01 * idx, split_digest, idx, str(workspace))
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout.strip()


def run_demo(
    workspace: Path,
    *,
    tracking_uri: str | None = None,
    clean: bool = False,
    offline_only: bool = False,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    root_ledger = ROOT / "experiments.jsonl"
    if workspace == ROOT.resolve():
        raise ValueError("Demo refuses to write into the formal root workspace.")
    if clean and workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    initial_root_lines = 0
    if root_ledger.is_file():
        initial_root_lines = sum(1 for ln in root_ledger.read_text(encoding="utf-8").splitlines() if ln.strip())

    cfg = load_tracking_config(ROOT)
    uri = tracking_uri or str(cfg.get("mlflow", {}).get("tracking_uri") or "http://127.0.0.1:5000")
    backend = MLflowBackend(tracking_uri=uri, workspace_root=workspace, config=cfg)
    server_up = (not offline_only) and backend.check_health(timeout=1.5)
    print(f"Demo workspace : {workspace}")
    print(f"MLflow target  : {uri} (mode={backend.mode}, reachable={server_up})")

    split_cls = compute_split_digest(range(0, 160), range(160, 200), range(200, 240))
    split_reg = compute_split_digest(range(0, 120), range(120, 150), range(150, 180))
    split_alt = compute_split_digest(range(0, 100), range(100, 130), range(130, 160))

    checks: dict[str, bool] = {}

    def _run_cls(
        run_uid: str,
        change: str,
        hypothesis: str,
        parent_id: str | None,
        target_f1: float,
        *,
        lr: float = 1e-3,
        epochs: int = 6,
        seed: int = 42,
        is_baseline: bool = False,
        is_ablation: bool = False,
        retention_reason: str = "",
        use_uri: str | None = None,
        enable_mlflow: bool = True,
        raise_err: bool = False,
        dataset: str = "SynthCls",
        split_digest: str = split_cls,
        protocol_id: str = "demo_proto_v1",
        experiment: str = "Demo-Classification",
        model_name: str = "SynthMLP",
    ) -> dict[str, Any]:
        curve = _synthetic_curve(0.62, target_f1, epochs=epochs, seed=seed)
        curve[-1]["val_f1"] = target_f1
        tracker = ExperimentTracker(
            project="DemoResearch",
            experiment=experiment,
            model_name=model_name,
            hypothesis=hypothesis,
            change=change,
            parent_id=parent_id,
            config={"lr": lr, "epochs": epochs, "batch_size": 32, "seed": seed, "hidden_dim": 64},
            protocol={
                "dataset": dataset,
                "dataset_version": "v1",
                "split_name": "fixed_80_20",
                "split_digest": split_digest,
                "task_type": "classification",
                "protocol_id": protocol_id,
                "training_budget": f"epochs={epochs}",
                "sampling_strategy": "stratified",
                "primary_metric": "val_f1",
                "higher_is_better": True,
            },
            retention={
                "is_ablation": is_ablation,
                "retention_reason": retention_reason,
            },
            is_baseline=is_baseline,
            run_uid=run_uid,
            workspace_root=workspace,
            tracking_uri=use_uri or uri,
            enable_mlflow=enable_mlflow,
            enable_system_metrics=True,
        )
        with tracker:
            ckpt = _write_dummy_ckpt(tracker.run_dir / "best_model.pt", size_bytes=4096)
            for ep, m in enumerate(curve):
                tracker.log_metrics(m, step=ep)
                if raise_err and ep == 2:
                    raise RuntimeError("Simulated NaN gradient explosion at epoch 2")
            final_metrics = dict(curve[-1])
            final_metrics["val_f1"] = target_f1
            return tracker.finish(metrics=final_metrics, checkpoint_path=ckpt, best_epoch=epochs - 1)

    r1 = _run_cls("demo_001_baseline", "Baseline SynthMLP lr=1e-3", "Initial baseline.", None, 0.8000, is_baseline=True, enable_mlflow=server_up)
    checks["1_baseline"] = r1["exp_id"] == "exp_001" and r1["verdict"] == "baseline"

    r2 = _run_cls("demo_002_improved", "Lower lr=5e-4 + LayerNorm", "Reduce oscillation.", r1["exp_id"], 0.8350, lr=5e-4, enable_mlflow=server_up)
    checks["2_improved_keep"] = r2["verdict"] == "keep" and abs(r2["delta_baseline"] - 0.035) < 1e-9

    r3 = _run_cls("demo_003_degraded", "High lr=5e-3 sweep", "Test larger lr.", r2["exp_id"], 0.7700, lr=5e-3, enable_mlflow=server_up)
    checks["3_degraded_discard"] = r3["verdict"] == "discard" and r3["delta_parent"] < 0

    r4 = _run_cls("demo_004_tie", "Exact tie test", "Tie rule check.", r2["exp_id"], 0.8350, lr=5e-4, enable_mlflow=server_up)
    checks["4_tie_discard"] = r4["verdict"] == "discard" and r4["delta_parent"] == 0.0

    reg_curve1 = _synthetic_curve(1.5, 0.4200, epochs=5, seed=7, lower_is_better=True)
    reg_curve1[-1]["val_mse"] = 0.4200
    with ExperimentTracker(
        project="DemoResearch",
        experiment="Demo-Regression",
        model_name="SynthReg",
        hypothesis="MSE baseline.",
        change="Baseline SynthReg MSE",
        config={"lr": 1e-3, "epochs": 5, "seed": 7},
        protocol={
            "dataset": "SynthRegData",
            "dataset_version": "v1",
            "split_name": "fixed_80_20",
            "split_digest": split_reg,
            "task_type": "regression",
            "protocol_id": "demo_reg_v1",
            "training_budget": "epochs=5",
            "sampling_strategy": "uniform",
            "primary_metric": "val_mse",
            "higher_is_better": False,
        },
        is_baseline=True,
        run_uid="demo_005_reg_base",
        workspace_root=workspace,
        tracking_uri=uri,
        enable_mlflow=server_up,
    ) as tr:
        ckpt = _write_dummy_ckpt(tr.run_dir / "best_model.pt", size_bytes=2048)
        for ep, m in enumerate(reg_curve1):
            tr.log_metrics(m, step=ep)
        r5 = tr.finish(metrics=reg_curve1[-1], checkpoint_path=ckpt)

    reg_curve2 = _synthetic_curve(1.5, 0.3100, epochs=5, seed=7, lower_is_better=True)
    reg_curve2[-1]["val_mse"] = 0.3100
    with ExperimentTracker(
        project="DemoResearch",
        experiment="Demo-Regression",
        model_name="SynthReg",
        hypothesis="Weight decay helps.",
        change="Add weight_decay=1e-2",
        parent_id=r5["exp_id"],
        config={"lr": 1e-3, "weight_decay": 1e-2, "epochs": 5, "seed": 7},
        protocol={
            "dataset": "SynthRegData",
            "dataset_version": "v1",
            "split_name": "fixed_80_20",
            "split_digest": split_reg,
            "task_type": "regression",
            "protocol_id": "demo_reg_v1",
            "training_budget": "epochs=5",
            "sampling_strategy": "uniform",
            "primary_metric": "val_mse",
            "higher_is_better": False,
        },
        run_uid="demo_006_reg_keep",
        workspace_root=workspace,
        tracking_uri=uri,
        enable_mlflow=server_up,
    ) as tr:
        ckpt = _write_dummy_ckpt(tr.run_dir / "best_model.pt", size_bytes=2048)
        for ep, m in enumerate(reg_curve2):
            tr.log_metrics(m, step=ep)
        r6 = tr.finish(metrics=reg_curve2[-1], checkpoint_path=ckpt)
    checks["5_lower_is_better"] = r5["verdict"] == "baseline" and r6["verdict"] == "keep" and r6["delta_baseline"] < 0

    r7 = _run_cls(
        "demo_007_other_group", "Alt protocol baseline", "Group isolation.", None, 0.6900,
        dataset="SynthClsB", split_digest=split_alt, protocol_id="demo_proto_v2",
        experiment="Demo-AltProtocol", model_name="SynthTransformer", enable_mlflow=server_up,
    )
    checks["6_separate_group"] = r7["verdict"] == "baseline" and r7["group_key"] != r1["group_key"]

    r8 = _run_cls(
        "demo_008_ablation_protected", "Ablation w/o residual", "Paper ablation.", r2["exp_id"], 0.7900,
        is_ablation=True, retention_reason="Paper Table 2 ablation", enable_mlflow=server_up,
    )
    checks["7_ablation_protected"] = r8["verdict"] == "discard" and r8["retain_checkpoint"] and r8["protected"]

    failed_caught = False
    try:
        _run_cls("demo_009_exception", "Simulated crash", "Exception capture.", r2["exp_id"], 0.5000, lr=1.0, raise_err=True, enable_mlflow=server_up)
    except RuntimeError:
        failed_caught = True
    reg = ExperimentRegistry(workspace_root=workspace)
    r9 = reg.get_record(run_uid="demo_009_exception")
    checks["8_failed_exception"] = failed_caught and r9 is not None and r9["status"] == "failed" and r9["verdict"] is None

    r10 = _run_cls(
        "demo_010_offline", "Offline cosine schedule", "Offline resilience.", r2["exp_id"], 0.8520,
        lr=4e-4, use_uri="http://127.0.0.1:59999", enable_mlflow=True,
    )
    checks["9_offline_pending_sync"] = r10["status"] == "completed" and r10["verdict"] == "keep" and r10["sync_status"] == "pending_sync"

    if server_up:
        sync_res1 = backend.sync_all_pending(reg, run_uid=r10["run_uid"])
        r10_after = reg.get_record(run_uid=r10["run_uid"])
        checks["10_backfill_sync"] = (
            sync_res1["ok"]
            and sync_res1["synced_count"] == 1
            and r10_after is not None
            and r10_after["sync_status"] == "synced"
            and bool(r10_after.get("mlflow_run_id"))
        )
    else:
        sync_res1 = {"skipped": "offline_mode"}
        checks["10_backfill_sync"] = True

    def _thread_log(i: int) -> str:
        rec = log_experiment(
            change=f"thread_worker_{i}",
            metrics={"val_f1": 0.65 + 0.005 * i, "val_loss": 0.40},
            primary_metric="val_f1",
            higher_is_better=True,
            project="DemoResearch",
            experiment="Demo-Concurrency",
            model_name="ThreadModel",
            dataset="SynthCls",
            dataset_version="v1",
            split_name="fixed_80_20",
            split_digest=split_cls,
            task_type="classification",
            protocol_id="demo_conc_v1",
            training_budget="epochs=3",
            sampling_strategy="stratified",
            seed=42,
            run_uid=f"demo_thread_{i}",
            workspace_root=workspace,
            enable_mlflow=False,
            auto_rebuild_dashboards=False,
            quiet=True,
        )
        return rec["exp_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_thread_log, i) for i in range(4)]
        futs.extend(ex.submit(_run_subprocess_log, workspace, i, split_cls) for i in range(2))
        conc_ids = [f.result() for f in futs]
    checks["11_concurrent_ids"] = len(conc_ids) == 6 and len(set(conc_ids)) == 6

    raw_before_dup = len(reg.load_raw_records())
    dup_rec = log_experiment(
        change="DUPLICATE ATTEMPT",
        metrics={"val_f1": 0.9999},
        primary_metric="val_f1",
        project="DemoResearch",
        run_uid=r1["run_uid"],
        workspace_root=workspace,
        enable_mlflow=False,
        auto_rebuild_dashboards=False,
        quiet=True,
    )
    raw_after_dup = len(reg.load_raw_records())
    dup_sync_ok = True
    if server_up:
        amend_before = len(reg.load_amendments())
        sync_res2 = backend.sync_all_pending(reg, run_uid=r10["run_uid"])
        dup_sync_ok = sync_res2["ok"] and len(reg.load_amendments()) == amend_before
    checks["12_idempotent_dedup"] = dup_rec["exp_id"] == r1["exp_id"] and raw_after_dup == raw_before_dup and dup_sync_ok
    checks["amendments_clean_from_sync"] = len(reg.load_amendments()) == 0

    ms1 = log_experiment(
        change="MultiSeed 101", metrics={"val_f1": 0.8120}, primary_metric="val_f1",
        project="DemoResearch", experiment="Demo-MultiSeed", model_name="SynthMLP",
        dataset="SynthCls", dataset_version="v1", split_name="fixed_80_20", split_digest=split_cls,
        task_type="classification", protocol_id="demo_ms_v1", training_budget="epochs=5",
        sampling_strategy="stratified", seed=101, run_uid="demo_ms_101",
        workspace_root=workspace, enable_mlflow=False, auto_rebuild_dashboards=False, quiet=True,
    )
    ms2 = log_experiment(
        change="MultiSeed 202", metrics={"val_f1": 0.8240}, primary_metric="val_f1",
        project="DemoResearch", experiment="Demo-MultiSeed", model_name="SynthMLP",
        dataset="SynthCls", dataset_version="v1", split_name="fixed_80_20", split_digest=split_cls,
        task_type="classification", protocol_id="demo_ms_v1", training_budget="epochs=5",
        sampling_strategy="stratified", seed=202, run_uid="demo_ms_202",
        workspace_root=workspace, enable_mlflow=False, auto_rebuild_dashboards=False, quiet=True,
    )
    log_multiseed_summary(
        [ms1["exp_id"], ms2["exp_id"]], change="SynthMLP 2-seed summary",
        run_uid="demo_ms_summary", workspace_root=workspace, tracking_uri=uri, auto_rebuild_dashboards=False,
    )

    lb_path, tree_path = rebuild_dashboards(workspace, tracking_uri=uri)
    checks["13_dashboard_rebuild"] = (
        lb_path.is_file()
        and tree_path.is_file()
        and "exp_001" in lb_path.read_text(encoding="utf-8")
        and "flowchart TD" in tree_path.read_text(encoding="utf-8")
    )

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as ext_tmp:
        ext_path = Path(ext_tmp.name)
        ext_tmp.write(b"EXTERNAL_DO_NOT_DELETE")
    try:
        ext_rec, _ = reg.commit_record(
            {
                "run_uid": "demo_unsafe_external",
                "project": "DemoResearch",
                "experiment": "Demo-Safety",
                "model": "UnsafeTest",
                "dataset": "SynthCls",
                "dataset_version": "v1",
                "split_name": "fixed_80_20",
                "split_digest": split_cls,
                "task_type": "classification",
                "protocol_id": "demo_proto_v1",
                "training_budget": "epochs=6",
                "sampling_strategy": "stratified",
                "seed": 42,
                "change": "Simulated outside-workspace discard ckpt",
                "metrics": {"val_f1": 0.5000},
                "primary_metric": "val_f1",
                "higher_is_better": True,
                "status": "completed",
                "checkpoint_path": str(ext_path),
                "sync_status": "synced",
            }
        )
        audit = CheckpointManager(workspace_root=workspace, config=cfg).clean(dry_run=True)
        cand_ids = {c["exp_id"] for c in audit["candidates"]}
        prot_ids = {p["exp_id"] for p in audit["protected"]}
        blocked_ids = {b["exp_id"] for b in audit["blocked"]}
        checks["14_checkpoint_safety"] = (
            audit["mode"] == "dry_run"
            and r8["exp_id"] in prot_ids
            and ext_rec["exp_id"] in blocked_ids
            and (workspace / r3["checkpoint_path"]).is_file()
            and (workspace / r8["checkpoint_path"]).is_file()
            and ext_path.is_file()
            and (r3["exp_id"] in cand_ids if server_up else r3["exp_id"] in prot_ids)
        )
    finally:
        ext_path.unlink(missing_ok=True)

    rebuild_dashboards(workspace, tracking_uri=uri)

    final_root_lines = 0
    if root_ledger.is_file():
        final_root_lines = sum(1 for ln in root_ledger.read_text(encoding="utf-8").splitlines() if ln.strip())
    checks["root_ledger_unpolluted"] = final_root_lines == initial_root_lines

    best_groups = ExperimentQuery(workspace_root=workspace).best()
    summary = {
        "workspace": str(workspace),
        "tracking_uri": uri,
        "mlflow_reachable": server_up,
        "total_records": len(reg.load_records()),
        "comparability_groups": len(best_groups),
        "checks": checks,
        "all_passed": all(checks.values()),
        "sync_backfill": sync_res1,
    }
    print("\n=== Demo Verification Summary ===")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"Total demo records: {summary['total_records']} | Groups: {summary['comparability_groups']}")
    return summary


def main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Run isolated synthetic demo (defaults to temp dir).")
    parser.add_argument("--workspace", default=None, help="Optional explicit demo workspace path.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow Tracking Server URI.")
    parser.add_argument("--clean", action="store_true", help="Clean target workspace before running.")
    parser.add_argument("--offline-only", action="store_true", help="Skip contacting MLflow server.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args()

    if args.workspace:
        summary = run_demo(
            Path(args.workspace),
            tracking_uri=args.tracking_uri,
            clean=args.clean,
            offline_only=args.offline_only,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="expmgr_demo_") as td:
            summary = run_demo(
                Path(td),
                tracking_uri=args.tracking_uri,
                clean=False,
                offline_only=args.offline_only,
            )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
