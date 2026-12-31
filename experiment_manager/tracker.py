"""Unified ExperimentTracker context manager and simplified logging API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .leaderboard import write_leaderboard
from .evaluation_rules import select_step
from .evaluation_protocol import Protocol, check_run, context, digest, require, required
from .lineage import write_experiment_tree
from .mlflow_backend import MLflowBackend
from .module_graph import module_fields
from .registry import ExperimentRegistry, resolve_parent
from .workspace import validate_model_registration
from .utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    collect_environment_info,
    compute_code_digest,
    configure_utf8_console,
    flatten_params,
    generate_run_uid,
    get_git_info,
    is_finite_number,
    load_tracking_config,
    now_iso,
    now_ms,
    resolve_workspace_root,
    sample_system_metrics,
    sanitize_dict,
    sanitize_metrics,
    to_workspace_relative_path,
    workspace_lock,
)


def rebuild_dashboards(
    workspace_root: str | Path | None = None,
    *,
    tracking_uri: str | None = None,
) -> tuple[Path, Path]:
    """Rebuild both LEADERBOARD.md and EXPERIMENT_TREE.md from local ledger."""
    registry = ExperimentRegistry(workspace_root=workspace_root)
    uri = tracking_uri or registry.config.get("mlflow", {}).get("tracking_uri")
    lb_path = write_leaderboard(registry, tracking_uri=uri)
    tree_path = write_experiment_tree(registry)
    return lb_path, tree_path


def _check_test_metric_warning(primary_metric: str, config: Mapping[str, Any]) -> None:
    if config.get("verdict", {}).get("warn_on_test_primary_metric", True):
        lowered = primary_metric.lower()
        if lowered.startswith("test_") or "/test" in lowered:
            print(
                f"[WARN] primary_metric='{primary_metric}' looks like a test metric. "
                "Model selection should use validation metrics by default.",
                file=sys.stderr,
            )


class ExperimentTracker:
    """Context manager that writes locally first, syncs to MLflow when reachable, and updates dashboards."""

    def __init__(
        self,
        *,
        project: str = "MyResearch",
        experiment: str = "Default",
        model_name: str = "unspecified",
        dataset: str = "default_dataset",
        hypothesis: str = "",
        change: str = "",
        parent_id: str | None = None,
        modules: Sequence[str] | None = None,
        parameter_count: int | None = None,
        parameter_range: Sequence[int] | None = None,
        resources: Mapping[str, float] | None = None,
        candidate: bool = False,
        primary_metric: str = "val_metric",
        higher_is_better: bool = True,
        config: Mapping[str, Any] | None = None,
        dataset_version: str = "v1",
        split_name: str = "default_split",
        split_digest: str = "unspecified",
        task_type: str = "generic",
        protocol_id: str | None = None,
        training_budget: str | None = None,
        sampling_strategy: str | None = None,
        seed: Any = None,
        seed_strategy: str | None = None,
        batch_id: str = "",
        min_delta: float | None = None,
        is_baseline: bool = False,
        is_ablation: bool = False,
        is_formal_paper: bool = False,
        retain_checkpoint: bool = False,
        retention_reason: str = "",
        protected: bool = False,
        depends_on_checkpoints: Sequence[str] | None = None,
        source_ref: str = "",
        custom_group: str = "",
        run_uid: str | None = None,
        workspace_root: str | Path | None = None,
        tracking_uri: str | None = None,
        enable_mlflow: bool | None = None,
        backend_mode: str | None = None,
        enable_system_metrics: bool | None = None,
        code_paths: Sequence[str | Path] | None = None,
        auto_rebuild_dashboards: bool = True,
        quiet: bool = False,
        protocol: Mapping[str, Any] | None = None,
        retention: Mapping[str, Any] | None = None,
    ) -> None:
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.tracking_config = load_tracking_config(self.workspace_root)
        self.registry = ExperimentRegistry(workspace_root=self.workspace_root, config=self.tracking_config)

        proto = dict(protocol or {})
        ret = dict(retention or {})

        self.project = str(project)
        self.project_id = str(project)
        self.experiment = str(experiment)
        env_model_id = os.environ.get("EXP_MODEL_ID")
        self.model_name = str(
            env_model_id if (model_name == "unspecified" and env_model_id) else model_name
        )
        validate_model_registration(self.model_name, self.workspace_root, self.tracking_config)

        self.dataset = str(proto.get("dataset", dataset))
        self.dataset_version = str(proto.get("dataset_version", dataset_version))
        self.split_name = str(proto.get("split_name", split_name))
        self.split_digest = str(proto.get("split_digest", split_digest))
        self.task_type = str(proto.get("task_type", task_type))
        self.protocol_id = str(
            proto.get("protocol_id")
            or protocol_id
            or self.tracking_config.get("project", {}).get("protocol_id", "protocol_v1")
        )
        self.hypothesis = str(hypothesis)
        self.change = str(change)
        self.parent_id = parent_id or None
        self.candidate = candidate or os.environ.get("EXP_CANDIDATE") == "1"
        self.evaluation = None
        self.eval_fields = {}
        managed = required(self.workspace_root)
        if managed or self.candidate:
            self.evaluation = Protocol(self.workspace_root).admit(self.candidate)
            p = self.evaluation.spec
            declared = proto.get("protocol_id") or protocol_id
            require(not declared or declared == p["protocol_id"], "Protocol ID mismatch")
            self.protocol_id = p["protocol_id"]
            require(not is_baseline, "Use candidate validation and freeze to establish a baseline")
            require(not self.candidate or not self.parent_id, "Candidates cannot have a parent")
            if os.environ.get("EXP_PROTOCOL_DIGEST"):
                require(os.environ["EXP_PROTOCOL_DIGEST"] == self.evaluation.fingerprint
                        and env_model_id == self.model_name, "Launcher protocol/model mismatch")
            self.resources = dict(resources or {})
            if parameter_count is not None:
                require(self.resources.setdefault("parameter_count", parameter_count) == parameter_count,
                        "Conflicting parameter counts")
            expected_range = p["resources"]["parameter_count"]
            require(parameter_range is None or list(parameter_range) == expected_range, "Parameter budget changed")
            parameter_count = self.resources.get("parameter_count") if modules is not None else None
            parameter_range = expected_range if modules is not None else None
        self.graph_fields = module_fields(modules, self.split_digest, parameter_count, parameter_range,
                                          require_split=not managed)
        self.primary_metric = str(proto.get("primary_metric", primary_metric))
        self.higher_is_better = bool(proto.get("higher_is_better", higher_is_better))
        self.batch_id = str(batch_id)
        self.min_delta = min_delta
        self.is_baseline = bool(is_baseline)
        self.is_ablation = bool(ret.get("is_ablation", is_ablation))
        self.is_formal_paper = bool(ret.get("is_formal_paper", is_formal_paper))
        self.retain_checkpoint = bool(ret.get("retain_checkpoint", retain_checkpoint))
        self.retention_reason = str(ret.get("retention_reason", retention_reason))
        self.protected = bool(ret.get("protected", protected))
        self.depends_on_checkpoints = list(ret.get("depends_on_checkpoints", depends_on_checkpoints) or [])
        self.source_ref = str(source_ref)
        self.custom_group = str(custom_group)
        self.auto_rebuild_dashboards = bool(auto_rebuild_dashboards)
        self.quiet = bool(quiet)

        sensitive_keys = self.tracking_config.get("artifacts", {}).get("sensitive_param_keys")
        self.user_config = sanitize_dict(config or {}, sensitive_keys=sensitive_keys)
        self.seed = seed if seed is not None else self.user_config.get("seed")
        self.seed_strategy = proto.get("seed_strategy", seed_strategy)
        self.training_budget = (
            proto.get("training_budget")
            or training_budget
            or (f"epochs={self.user_config['epochs']}" if "epochs" in self.user_config else "unspecified")
        )
        self.sampling_strategy = (
            proto.get("sampling_strategy")
            or sampling_strategy
            or str(self.user_config.get("sampling_strategy") or "default")
        )

        self.run_uid = str(run_uid or generate_run_uid())
        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.run_dir = self.workspace_root / "runs" / self.date_str / self.run_uid
        self.run_dir_rel = to_workspace_relative_path(self.run_dir, self.workspace_root)

        mlf_cfg = self.tracking_config.get("mlflow", {})
        env_uri = os.environ.get("EXP_TRACKING_URI")
        self.tracking_uri = tracking_uri or env_uri or str(mlf_cfg.get("tracking_uri") or "http://127.0.0.1:5000")
        self.enable_mlflow = bool(mlf_cfg.get("enabled", True)) if enable_mlflow is None else bool(enable_mlflow)
        self.backend_mode = "rest"
        self.enable_system_metrics = (
            bool(mlf_cfg.get("enable_system_metrics", True))
            if enable_system_metrics is None
            else bool(enable_system_metrics)
        )
        self.code_paths = list(code_paths) if code_paths is not None else None

        self._started = False
        self._finished = False
        self._start_iso = ""
        self._start_ms = 0
        self._start_mono = 0.0
        self._git_info: dict[str, Any] = {}
        self._code_digest = ""
        self._env_info: dict[str, Any] = {}
        self._step_history: list[dict[str, Any]] = []
        self._last_validation_step = -1
        self._best_epoch: int | None = None
        self._best_metric_val: float | None = None
        self._best_step_metrics: dict[str, float] = {}
        self._last_step_metrics: dict[str, float] = {}
        self._mlflow_backend: MLflowBackend | None = None
        self._mlflow_online = False
        self._mlflow_exp_id = ""
        self._mlflow_run_id = ""
        self._mlflow_run_url = ""
        self._committed_record: dict[str, Any] | None = None

        if self.evaluation:
            p = self.evaluation.spec
            e = p["evaluation"]
            if os.environ.get("EXP_PLAN_DIGEST"):
                plan = [{**self.user_config, "seed": self.seed}, modules, self.resources]
                require(digest(plan) == os.environ["EXP_PLAN_DIGEST"], "Launcher and tracker plans differ")
            require(self.primary_metric == e["primary_metric"] and self.higher_is_better == e["higher_is_better"],
                    "Metric or selection direction mismatch")
            require(self.min_delta in (None, p["statistics"]["min_delta"]), "min_delta mismatch")
            self.min_delta = p["statistics"]["min_delta"]
            require(self.training_budget == f"epochs={p['training']['fixed']['epochs']}", "Budget mismatch")
            require(not self.seed_strategy or self.seed_strategy == f"single:{self.seed}", "Seed strategy mismatch")
            if self.candidate:
                self.enable_mlflow = False

        _check_test_metric_warning(self.primary_metric, self.tracking_config)

    @property
    def record(self) -> dict[str, Any] | None:
        return self._committed_record

    @property
    def mlflow_online(self) -> bool:
        return self._mlflow_online

    def start(self) -> "ExperimentTracker":
        if self._started:
            return self
        records = self.registry.load_records()
        resolve_parent(records, self.parent_id, candidate=self.candidate)
        if self.evaluation:
            live = Protocol(self.workspace_root).admit(self.candidate)
            require(live.fingerprint == self.evaluation.fingerprint, "Protocol changed before start")
            trial = check_run(live, records, self.model_name, self.user_config,
                              self.seed, self.graph_fields.get("modules"), self.resources, self.candidate)
            self.eval_fields = {"protocol_digest": live.fingerprint, "trial_digest": trial,
                                "resources": self.resources, "evaluation_context": context(vars(self))}
            if not self.candidate:
                require(live.entry["candidates"][str(self.seed)]["group"] == self.eval_fields["evaluation_context"],
                        "Run differs from verified baseline context")
        self._started = True
        self._start_iso = now_iso()
        self._start_ms = now_ms()
        self._start_mono = time.monotonic()

        if self.run_dir.exists() and any(self.run_dir.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing run directory: {self.run_dir}")
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._git_info = get_git_info(self.workspace_root)
        self._code_digest = compute_code_digest(self.code_paths, self.workspace_root)
        self._env_info = collect_environment_info()

        atomic_write_json(self.run_dir / "config.json", self.user_config)
        atomic_write_json(
            self.run_dir / "manifest.json",
            {
                "run_uid": self.run_uid,
                "project": self.project,
                "experiment": self.experiment,
                "model_name": self.model_name,
                "dataset": self.dataset,
                "dataset_version": self.dataset_version,
                "split_name": self.split_name,
                "split_digest": self.split_digest,
                "task_type": self.task_type,
                "protocol_id": self.protocol_id,
                "training_budget": self.training_budget,
                "sampling_strategy": self.sampling_strategy,
                "seed": self.seed,
                "parent_id": self.parent_id,
                **self.eval_fields,
                **self.graph_fields,
                "hypothesis": self.hypothesis,
                "change": self.change,
                "primary_metric": self.primary_metric,
                "higher_is_better": self.higher_is_better,
                "start_time": self._start_iso,
                "status": "running",
                "git": self._git_info,
                "code_digest": self._code_digest,
                "environment": self._env_info,
                "source_ref": self.source_ref,
            },
        )

        # Connect to MLflow softly; never crash training when offline.
        if self.enable_mlflow:
            try:
                backend = MLflowBackend(
                    tracking_uri=self.tracking_uri,
                    workspace_root=self.workspace_root,
                    config=self.tracking_config,
                    backend_mode=self.backend_mode,
                )
                if backend.check_health():
                    exp_name = (
                        self.experiment
                        if self.experiment.startswith(f"{self.project_id}/")
                        else f"{self.project_id}/{self.experiment}"
                    )
                    run_name = f"{self.model_name}__{self.run_uid[:12]}"
                    tags = {
                        "project_id": self.project_id,
                        "run_uid": self.run_uid,
                        "parent_id": self.parent_id or "",
                        "protocol_id": self.protocol_id,
                        "batch_id": self.batch_id,
                        "model": self.model_name,
                        "dataset": self.dataset,
                        "dataset_version": self.dataset_version,
                        "split_name": self.split_name,
                        "split_digest": self.split_digest,
                        "task_type": self.task_type,
                        "primary_metric": self.primary_metric,
                        "higher_is_better": str(self.higher_is_better),
                        "hypothesis": self.hypothesis,
                        "change": self.change,
                        "status": "running",
                        "git_commit": self._git_info.get("git_commit", "no-git"),
                        "code_digest": self._code_digest,
                    }
                    params = dict(self.user_config)
                    params.setdefault("model_name", self.model_name)
                    params.setdefault("dataset", self.dataset)
                    if self.seed is not None:
                        params.setdefault("seed", self.seed)
                    exp_id, run_id = backend.start_run(
                        experiment_name=exp_name,
                        run_name=run_name,
                        tags=tags,
                        params=params,
                        start_time_ms=self._start_ms,
                    )
                    self._mlflow_backend = backend
                    self._mlflow_online = True
                    self._mlflow_exp_id = exp_id
                    self._mlflow_run_id = run_id
                    self._mlflow_run_url = backend.build_run_url(exp_id, run_id)
            except Exception:
                self._mlflow_online = False
                self._mlflow_backend = None

        return self

    def __enter__(self) -> "ExperimentTracker":
        return self.start()

    def log_predictions(self, truth, predictions, *, step: int) -> float:
        """Score one validation step without saving predictions or labels."""
        require(self.evaluation is not None, "Initialize and validate an evaluation protocol first")
        self.start()
        require(type(step) is int and self._last_validation_step < step < self.user_config["epochs"],
                "Validation epochs must be increasing, zero-based and within the approved budget")
        require(truth is not None, "Missing validation targets")
        score = self.evaluation.score(truth, predictions)
        self._record_step({self.primary_metric: score}, step=step)
        self._last_validation_step = step
        return score

    def log_metrics(self, metrics: Mapping[str, Any], *, step: int | None = None,
                    timestamp_ms: int | None = None) -> None:
        require(not self.evaluation or self.primary_metric not in metrics,
                "Use log_predictions for the validation metric")
        self._record_step(metrics, step=step, timestamp_ms=timestamp_ms)

    def _record_step(
        self,
        metrics: Mapping[str, Any],
        *,
        step: int | None = None,
        timestamp_ms: int | None = None,
    ) -> None:
        if not self._started:
            self.start()
        if self._finished:
            return

        effective_step = len(self._step_history) if step is None else int(step)
        ts = timestamp_ms if timestamp_ms is not None else now_ms()
        valid, invalid = sanitize_metrics(metrics)

        if self.enable_system_metrics:
            sys_metrics = sample_system_metrics()
            for sk, sv in sys_metrics.items():
                valid.setdefault(sk, sv)

        entry = {
            "step": effective_step,
            "timestamp_ms": ts,
            "metrics": valid,
            "invalid_metrics": invalid,
        }
        self._step_history.append(entry)
        append_jsonl(self.run_dir / "train_log.jsonl", entry)

        self._last_step_metrics.update(valid)
        if self.primary_metric in valid:
            val = valid[self.primary_metric]
            selection = self.evaluation.spec["evaluation"]["selection"] if self.evaluation else "best"
            if select_step(val, self._best_metric_val, self.higher_is_better, selection):
                self._best_metric_val = val
                self._best_epoch = effective_step
                self._best_step_metrics = dict(valid)

        if self._mlflow_online and self._mlflow_backend is not None and self._mlflow_run_id:
            try:
                self._mlflow_backend.log_step_metrics(self._mlflow_run_id, valid, step=effective_step, timestamp_ms=ts)
            except Exception:
                # Server dropped mid-run; switch cleanly to offline fallback.
                self._mlflow_online = False

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> bool:
        """Optionally upload a single safe artifact when MLflow is online."""
        if not (self._mlflow_online and self._mlflow_backend is not None and self._mlflow_run_id):
            return False
        try:
            ok, _ = self._mlflow_backend.log_safe_artifact(
                self._mlflow_run_id, path, artifact_path=artifact_path
            )
            return ok
        except Exception:
            self._mlflow_online = False
            return False

    def finish(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        checkpoint_path: str | Path | None = None,
        notes: str = "",
        analysis: str = "",
        next_step: str = "",
        status: str = "completed",
        error_type: str = "",
        error_message: str = "",
        error_stage: str = "",
        best_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Finalize run locally, commit idempotently to JSONL ledger, sync MLflow, and refresh dashboards."""
        if not self._started:
            self.start()
        if self._finished and self._committed_record is not None:
            return self._committed_record
        if self.evaluation:
            require(best_epoch is None and self.primary_metric not in (metrics or {}),
                    "The evaluator controls the primary metric and selected step")
            metrics = {**(metrics or {}), **self._best_step_metrics}
        self._finished = True

        end_iso = now_iso()
        end_ms = now_ms()
        duration_sec = round(max(0.0, time.monotonic() - self._start_mono), 4)

        # Build final metrics: prefer explicit metrics, else best step metrics, else last step metrics.
        final_raw: dict[str, Any] = {}
        if metrics is not None:
            final_raw = dict(metrics)
        elif self._best_step_metrics:
            final_raw = dict(self._best_step_metrics)
        elif self._last_step_metrics:
            final_raw = dict(self._last_step_metrics)

        resolved_best_epoch = best_epoch if best_epoch is not None else self._best_epoch

        # Save structured train_log.json for easy offline review and MLflow backfill.
        atomic_write_json(self.run_dir / "train_log.json", self._step_history)

        ckpt_rel = to_workspace_relative_path(checkpoint_path, self.workspace_root) if checkpoint_path else ""
        result_path = self.run_dir / "result.json"
        result_rel = to_workspace_relative_path(result_path, self.workspace_root)

        # Preliminary MLflow sync status before finalizing.
        sync_status = "pending_sync"
        payload: dict[str, Any] = {
            "run_uid": self.run_uid,
            "project_id": self.project_id,
            "project": self.project,
            "experiment": self.experiment,
            "batch_id": self.batch_id,
            "parent_id": self.parent_id,
            **self.eval_fields,
            **self.graph_fields,
            "model": self.model_name,
            "dataset": self.dataset,
            "dataset_version": self.dataset_version,
            "split_name": self.split_name,
            "split_digest": self.split_digest,
            "task_type": self.task_type,
            "protocol_id": self.protocol_id,
            "training_budget": self.training_budget,
            "sampling_strategy": self.sampling_strategy,
            "seed": self.seed,
            "seed_strategy": self.seed_strategy,
            "custom_group": self.custom_group,
            "hypothesis": self.hypothesis,
            "change": self.change,
            "params": self.user_config,
            "metrics": final_raw,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
            "best_epoch": resolved_best_epoch,
            "status": status,
            "analysis": analysis,
            "next_step": next_step,
            "notes": notes,
            "error_type": error_type,
            "error_message": error_message,
            "error_stage": error_stage,
            "start_time": self._start_iso,
            "end_time": end_iso,
            "duration_sec": duration_sec,
            "git_commit": self._git_info.get("git_commit", "no-git"),
            "git_dirty": bool(self._git_info.get("git_dirty", False)),
            "code_digest": self._code_digest,
            "checkpoint_path": ckpt_rel,
            "retain_checkpoint": self.retain_checkpoint,
            "retention_reason": self.retention_reason,
            "protected": self.protected,
            "is_ablation": self.is_ablation,
            "is_formal_paper": self.is_formal_paper,
            "depends_on_checkpoints": self.depends_on_checkpoints,
            "result_path": result_rel,
            "run_dir": self.run_dir_rel,
            "mlflow_run_id": self._mlflow_run_id,
            "mlflow_experiment_id": self._mlflow_exp_id,
            "mlflow_run_url": self._mlflow_run_url,
            "sync_status": sync_status,
            "source_ref": self.source_ref,
        }
        if self.min_delta is not None:
            payload["min_delta"] = self.min_delta

        # Commit locally FIRST so research facts are never lost if MLflow fails.
        if self.candidate:
            if status == "completed" and self.primary_metric not in final_raw:
                payload.update(status="invalid", error_message="Missing validation predictions")
            payload["result_path"] = f"{self.run_dir_rel}/candidate.json"
            atomic_write_json(self.run_dir / "candidate.json", payload)
            with workspace_lock(self.workspace_root):
                Protocol(self.workspace_root).admit(True).candidate(payload)
            self._committed_record = payload
            return payload
        record, _created = self.registry.commit_record(payload, is_baseline=self.is_baseline,
                                                       _evaluation=self.evaluation)

        # Save result.json and train_log.md inside the run directory.
        atomic_write_json(result_path, record)
        md_lines = [
            f"# {record['exp_id']} ({record['run_uid']})",
            "",
            f"- **Model**: {record['model']} | **Dataset**: {record['dataset']}@{record['dataset_version']}",
            f"- **Status**: `{record['status']}` | **Verdict**: `{record.get('verdict') or '—'}`",
            f"- **Parent**: `{record.get('parent_id') or '—'}` | **Baseline**: `{record.get('baseline_id') or '—'}`",
            f"- **Hypothesis**: {record.get('hypothesis') or '—'}",
            f"- **Change**: {record.get('change') or '—'}",
            f"- **Primary Metric**: `{record['primary_metric']}` = {record['metrics'].get(record['primary_metric'], 'N/A')} (best_epoch={record.get('best_epoch')})",
            f"- **Duration**: {duration_sec:.4f}s | **Git**: `{record['git_commit']}` | **Code Digest**: `{record['code_digest']}`",
            "",
        ]
        if error_message:
            md_lines += [
                "## Error",
                "",
                f"- **Stage**: `{error_stage}`",
                f"- **Type**: `{error_type}`",
                f"- **Message**: {error_message}",
                "",
            ]
        if notes or analysis or next_step:
            md_lines += [
                "## Notes",
                "",
                notes or "",
                analysis or "",
                next_step or "",
                "",
            ]
        atomic_write_text(self.run_dir / "train_log.md", "\n".join(md_lines))

        # Finalize MLflow run if currently online.
        if self._mlflow_online and self._mlflow_backend is not None and self._mlflow_run_id:
            try:
                step_keys = {
                    str(k)
                    for entry in self._step_history
                    for k in (entry.get("metrics") or {}).keys()
                }
                final_mlflow_metrics: dict[str, float] = {}
                for k, v in (record.get("metrics") or {}).items():
                    if not is_finite_number(v):
                        continue
                    if k not in step_keys:
                        final_mlflow_metrics[k] = float(v)
                    else:
                        final_mlflow_metrics[f"final_{k}"] = float(v)
                pm = record["primary_metric"]
                if pm in (record.get("metrics") or {}) and is_finite_number(record["metrics"][pm]):
                    final_mlflow_metrics[f"best_{pm}"] = float(record["metrics"][pm])
                if is_finite_number(resolved_best_epoch):
                    final_mlflow_metrics["best_epoch"] = float(resolved_best_epoch)
                final_mlflow_metrics["duration_sec"] = duration_sec

                tags = self._mlflow_backend._build_tags_from_record(record)
                run_name = f"{record['exp_id']}__{record['model']}__{self.run_uid[:12]}"
                artifacts = [
                    self.run_dir / name
                    for name in ("config.json", "manifest.json", "train_log.json", "result.json", "train_log.md")
                    if (self.run_dir / name).is_file()
                ]
                self._mlflow_backend.finalize_run(
                    self._mlflow_run_id,
                    run_name=run_name,
                    final_metrics=final_mlflow_metrics,
                    tags=tags,
                    status=record["status"],
                    end_time_ms=end_ms,
                    artifacts=artifacts,
                )
                self.registry.update_sync_state(
                    self.run_uid,
                    {
                        "exp_id": record["exp_id"],
                        "mlflow_run_id": self._mlflow_run_id,
                        "mlflow_experiment_id": self._mlflow_exp_id,
                        "mlflow_run_url": self._mlflow_run_url,
                        "sync_status": "synced",
                    },
                )
                record["sync_status"] = "synced"
                record["mlflow_run_id"] = self._mlflow_run_id
                record["mlflow_experiment_id"] = self._mlflow_exp_id
                record["mlflow_run_url"] = self._mlflow_run_url
                atomic_write_json(result_path, record)
            except Exception:
                self._mlflow_online = False
                record["sync_status"] = "pending_sync"

        self._committed_record = record

        if self.auto_rebuild_dashboards:
            rebuild_dashboards(self.workspace_root, tracking_uri=self.tracking_uri)

        if not self.quiet:
            pm = record["primary_metric"]
            val = record["metrics"].get(pm)
            val_txt = f"{val:.4f}" if is_finite_number(val) else "N/A"
            db = record.get("delta_baseline")
            db_txt = f"{db:+.4f}" if is_finite_number(db) else "—"
            tag = record.get("verdict") if record["status"] == "completed" else record["status"]
            print(
                f"[{record['exp_id']}] {tag} {pm}={val_txt} delta_base={db_txt} "
                f"mlflow={record.get('sync_status', 'pending_sync')}"
            )

        return record

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._finished:
            return False
        if exc_type is None:
            self.finish(status="completed")
            return False
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            self.finish(
                status="interrupted",
                error_type=exc_type.__name__,
                error_message=str(exc_val) or "Interrupted by user/signal",
                error_stage="training",
            )
            return False

        tb_tail = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))[-1500:]
        self.finish(
            status="failed",
            error_type=exc_type.__name__,
            error_message=str(exc_val),
            error_stage="training",
            notes=tb_tail,
        )
        return False


def log_experiment(
    *,
    change: str,
    metrics: Mapping[str, Any],
    primary_metric: str,
    higher_is_better: bool = True,
    project: str = "MyResearch",
    experiment: str = "Default",
    model_name: str = "unspecified",
    dataset: str = "default_dataset",
    dataset_version: str = "v1",
    split_name: str = "default_split",
    split_digest: str = "unspecified",
    task_type: str = "generic",
    protocol_id: str | None = None,
    training_budget: str | None = None,
    sampling_strategy: str | None = None,
    seed: Any = None,
    seed_strategy: str | None = None,
    batch_id: str = "",
    hypothesis: str = "",
    parent_id: str | None = None,
    modules: Sequence[str] | None = None,
    parameter_count: int | None = None,
    parameter_range: Sequence[int] | None = None,
    resources: Mapping[str, float] | None = None,
    candidate: bool = False,
    validation_predictions: Sequence[tuple[int, Sequence[Any], Sequence[Any]]] | None = None,
    is_baseline: bool = False,
    min_delta: float | None = None,
    config: Mapping[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    is_ablation: bool = False,
    is_formal_paper: bool = False,
    retain_checkpoint: bool = False,
    retention_reason: str = "",
    protected: bool = False,
    depends_on_checkpoints: Sequence[str] | None = None,
    notes: str = "",
    analysis: str = "",
    next_step: str = "",
    status: str = "completed",
    error_type: str = "",
    error_message: str = "",
    error_stage: str = "",
    best_epoch: int | None = None,
    step_metrics: Sequence[tuple[int, Mapping[str, Any]]] | None = None,
    run_uid: str | None = None,
    source_ref: str = "",
    custom_group: str = "",
    workspace_root: str | Path | None = None,
    tracking_uri: str | None = None,
    enable_mlflow: bool | None = None,
    backend_mode: str | None = None,
    auto_rebuild_dashboards: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """Simplified one-call API to register already-completed (or external) experiment results."""
    if run_uid:
        existing_registry = ExperimentRegistry(workspace_root=workspace_root)
        existing = existing_registry.get_record(run_uid=str(run_uid))
        if existing is not None:
            return existing

    tracker = ExperimentTracker(
        project=project,
        experiment=experiment,
        model_name=model_name,
        dataset=dataset,
        dataset_version=dataset_version,
        split_name=split_name,
        split_digest=split_digest,
        task_type=task_type,
        protocol_id=protocol_id,
        training_budget=training_budget,
        sampling_strategy=sampling_strategy,
        seed=seed,
        seed_strategy=seed_strategy,
        batch_id=batch_id,
        hypothesis=hypothesis,
        change=change,
        parent_id=parent_id,
        modules=modules,
        parameter_count=parameter_count,
        parameter_range=parameter_range,
        resources=resources,
        candidate=candidate,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        config=config,
        min_delta=min_delta,
        is_baseline=is_baseline,
        is_ablation=is_ablation,
        is_formal_paper=is_formal_paper,
        retain_checkpoint=retain_checkpoint,
        retention_reason=retention_reason,
        protected=protected,
        depends_on_checkpoints=depends_on_checkpoints,
        run_uid=run_uid,
        source_ref=source_ref,
        custom_group=custom_group,
        workspace_root=workspace_root,
        tracking_uri=tracking_uri,
        enable_mlflow=enable_mlflow,
        backend_mode=backend_mode,
        enable_system_metrics=False,
        auto_rebuild_dashboards=auto_rebuild_dashboards,
        quiet=quiet,
    )
    if tracker.evaluation:
        require(primary_metric not in metrics and best_epoch is None, "Supply validation_predictions instead of scores")
    tracker.start()
    for step, truth, preds in validation_predictions or ():
        tracker.log_predictions(truth, preds, step=step)
    if step_metrics:
        for step, m in step_metrics:
            tracker.log_metrics(m, step=step)
    return tracker.finish(
        metrics=metrics,
        checkpoint_path=checkpoint_path,
        notes=notes,
        analysis=analysis,
        next_step=next_step,
        status=status,
        error_type=error_type,
        error_message=error_message,
        error_stage=error_stage,
        best_epoch=best_epoch,
    )


def log_multiseed_summary(
    exp_ids: Sequence[str],
    *,
    change: str = "",
    hypothesis: str = "",
    parent_id: str | None = None,
    is_baseline: bool = False,
    notes: str = "",
    is_formal_paper: bool = False,
    retain_checkpoint: bool = False,
    retention_reason: str = "",
    run_uid: str | None = None,
    workspace_root: str | Path | None = None,
    tracking_uri: str | None = None,
    auto_rebuild_dashboards: bool = True,
) -> dict[str, Any]:
    """Commit a multi-seed mean±std summary record and refresh dashboards."""
    registry = ExperimentRegistry(workspace_root=workspace_root)
    record, _created = registry.aggregate_multiseed(
        exp_ids,
        run_uid=run_uid,
        change=change,
        hypothesis=hypothesis,
        parent_id=parent_id,
        is_baseline=is_baseline,
        notes=notes,
        is_formal_paper=is_formal_paper,
        retain_checkpoint=retain_checkpoint,
        retention_reason=retention_reason,
    )
    if auto_rebuild_dashboards:
        rebuild_dashboards(workspace_root, tracking_uri=tracking_uri)
    return record


def amend_experiment(
    exp_id: str,
    *,
    analysis: str | None = None,
    next_step: str | None = None,
    status: str | None = None,
    retain_checkpoint: bool | None = None,
    retention_reason: str | None = None,
    protected: bool | None = None,
    notes: str | None = None,
    reason: str = "",
    workspace_root: str | Path | None = None,
    auto_rebuild_dashboards: bool = True,
) -> dict[str, Any]:
    """Append a non-destructive post-hoc amendment (preserves original JSONL row)."""
    updates: dict[str, Any] = {}
    if analysis is not None:
        updates["analysis"] = analysis
    if next_step is not None:
        updates["next_step"] = next_step
    if status is not None:
        updates["status"] = status
    if retain_checkpoint is not None:
        updates["retain_checkpoint"] = retain_checkpoint
    if retention_reason is not None:
        updates["retention_reason"] = retention_reason
    if protected is not None:
        updates["protected"] = protected
    if notes is not None:
        updates["notes"] = notes

    registry = ExperimentRegistry(workspace_root=workspace_root)
    amendment = registry.add_amendment(exp_id, updates, reason=reason)
    if auto_rebuild_dashboards:
        rebuild_dashboards(workspace_root)
    return amendment


def add_log_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard experiment-tracking CLI flags to any training script ArgumentParser."""
    grp = parser.add_argument_group("Experiment Tracking")
    grp.add_argument("--project", default="MyResearch")
    grp.add_argument("--experiment", default="Default")
    grp.add_argument("--hypothesis", default="")
    grp.add_argument("--change", default="")
    grp.add_argument("--parent_id", default=None)
    grp.add_argument("--protocol_id", default="protocol_v1")
    grp.add_argument("--batch_id", default="")
    grp.add_argument("--is_baseline", action="store_true")
    grp.add_argument("--is_ablation", action="store_true")
    grp.add_argument("--is_formal_paper", action="store_true")
    grp.add_argument("--retain_checkpoint", action="store_true")
    grp.add_argument("--retention_reason", default="")
    grp.add_argument("--notes", default="")
    return parser


def _main() -> int:
    configure_utf8_console()
    parser = argparse.ArgumentParser(description="Rebuild LEADERBOARD.md and EXPERIMENT_TREE.md from experiments.jsonl.")
    parser.add_argument("--workspace", default=None, help="Workspace root path.")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow URI for links.")
    args = parser.parse_args()
    lb, tree = rebuild_dashboards(args.workspace, tracking_uri=args.tracking_uri)
    print(f"Rebuilt: {lb}")
    print(f"Rebuilt: {tree}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
