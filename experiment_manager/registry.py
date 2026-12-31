"""Append-only experiment registry, comparability grouping, verdicts, and multi-seed summary."""

from __future__ import annotations

import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from .module_graph import module_fields
from .evaluation_protocol import Protocol, check_run, context, digest, require, required
from .layout import Layout
from .evaluation_rules import improves
from .versions import EVALUATION_VERSION, FORMATS, FRAMEWORK_VERSION, check_formats, check_version
from .utils import (
    append_jsonl,
    atomic_write_json,
    format_exp_id,
    generate_run_uid,
    is_finite_number,
    load_tracking_config,
    now_iso,
    parse_exp_id,
    read_jsonl,
    resolve_workspace_root,
    sanitize_dict,
    sanitize_metrics,
    workspace_lock,
)

VALID_STATUSES = frozenset({"running", "completed", "failed", "interrupted", "invalid"})
VALID_VERDICTS = frozenset({"baseline", "keep", "discard"})
IMMUTABLE_AMENDMENT_KEYS = frozenset({"exp_id", "run_uid", "timestamp", "project_id",
                                      "framework_version", "schema_version", "workspace_version", "evaluation_version",
                                      "modules", "parameter_count", "parameter_range", "protocol_digest",
                                      "verified_baseline", "trial_digest", "resources", "evaluation_context"})


def resolve_parent(records, parent_id, *, candidate=False, validate=True):
    if parent_id is None or parent_id == "":
        return None
    require(not candidate, "Candidates cannot have a parent")
    parent = next((row for row in records if row["exp_id"] == parent_id), None)
    require(parent is not None or not validate, f"Parent experiment does not exist: {parent_id}")
    return parent


def build_comparability_profile(
    record_like: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str]:
    """Build deterministic comparability profile covering all 8 fairness dimensions.

    Returns `(comparability_dict, group_key, group_label)`.
    Experiments differing on ANY comparability dimension receive distinct group keys
    so they are never ranked against each other.
    """
    params = record_like.get("params") or {}
    if not isinstance(params, Mapping):
        params = {}

    project_id = str(record_like.get("project_id") or record_like.get("project") or "MyResearch")
    dataset = str(record_like.get("dataset") or "default_dataset")
    dataset_version = str(record_like.get("dataset_version") or "v1")
    split_name = str(record_like.get("split_name") or "default_split")
    split_digest = str(record_like.get("split_digest") or "unspecified")
    task_type = str(record_like.get("task_type") or "generic")
    protocol_id = str(record_like.get("protocol_id") or "protocol_v1")
    primary_metric = str(record_like.get("primary_metric") or "val_metric")
    higher_is_better = bool(record_like.get("higher_is_better", True))

    training_budget = str(
        record_like.get("training_budget")
        or (f"epochs={params['epochs']}" if "epochs" in params else "unspecified")
    )
    sampling_strategy = str(
        record_like.get("sampling_strategy") or params.get("sampling_strategy") or "default"
    )

    if record_like.get("seed_strategy"):
        seed_strategy = str(record_like["seed_strategy"])
    elif record_like.get("is_multiseed_summary"):
        seeds = record_like.get("seeds") or []
        seed_strategy = "multi:" + ",".join(str(s) for s in sorted(seeds))
    elif "seed" in record_like and record_like["seed"] is not None:
        seed_strategy = f"single:{record_like['seed']}"
    elif "seed" in params and params["seed"] is not None:
        seed_strategy = f"single:{params['seed']}"
    else:
        seed_strategy = "single:unspecified"

    custom_group = str(record_like.get("custom_group") or "").strip()

    profile = {
        "project_id": project_id,
        "dataset": dataset,
        "dataset_version": dataset_version,
        "split_name": split_name,
        "split_digest": split_digest,
        "task_type": task_type,
        "protocol_id": protocol_id,
        "primary_metric": primary_metric,
        "higher_is_better": higher_is_better,
        "training_budget": training_budget,
        "sampling_strategy": sampling_strategy,
        "seed_strategy": seed_strategy,
    }
    if custom_group:
        profile["custom_group"] = custom_group
    if record_like.get("protocol_digest"):
        profile["protocol_digest"] = record_like["protocol_digest"]
    if record_like.get("modules") is not None:
        # The enabled set varies within a graph. Backbone and budget must stay fixed.
        profile["graph_model"] = str(record_like.get("model") or record_like.get("model_name") or "unspecified")
        profile["parameter_range"] = record_like.get("parameter_range")

    group_key = json.dumps(profile, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    arrow = "↑" if higher_is_better else "↓"
    label_parts = [
        f"{dataset}@{dataset_version}",
        split_name,
        f"split={split_digest[:8]}",
        task_type,
        protocol_id,
        training_budget,
        f"sample={sampling_strategy}",
        seed_strategy,
    ]
    if custom_group:
        label_parts.append(custom_group)
    if "protocol_digest" in profile:
        label_parts.append(f"frozen={profile['protocol_digest'][:10]}")
    if "graph_model" in profile:
        label_parts.append(f"graph={profile['graph_model']}")
        if profile["parameter_range"]:
            low, high = profile["parameter_range"]
            label_parts.append(f"params={low}..{high}")
    group_label = f"{' / '.join(label_parts)} · {primary_metric} {arrow}"
    return profile, group_key, group_label


def active_rounds(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Latest valid rounds for verdicts, ranking and queries. A revoked baseline closes its round."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in records:
        key = str(row.get("group_key") or row.get("group_label") or "default")
        if row.get("verdict") == "baseline":
            groups[key] = []
        pm = row.get("primary_metric")
        if row.get("status") != "completed" or not pm or not is_finite_number((row.get("metrics") or {}).get(pm)):
            continue
        if row.get("verdict") != "baseline" and key in groups and not groups[key]:
            continue
        groups.setdefault(key, []).append(row)
    return {key: rows for key, rows in groups.items() if rows}


class ExperimentRegistry:
    """Manages append-only JSONL ledger, amendments, sync state, and comparability verdicts."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.config = dict(config) if config is not None else load_tracking_config(self.workspace_root)
        self.layout = Layout(self.workspace_root)
        self.ledger_file = self.layout.ledger
        self.amendments_file = self.layout.amendments
        self.sync_state_file = self.layout.sync

    def ensure_initialized(self) -> None:
        """Ensure ledger file exists (empty if new workspace)."""
        self.ledger_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_file.exists():
            self.ledger_file.touch()

    def load_raw_records(self) -> list[dict[str, Any]]:
        """Load immutable raw experiment records from experiments.jsonl."""
        rows = read_jsonl(self.ledger_file)
        ids, uids = set(), set()
        for row in rows:
            check_formats(row)
            check_version(row, "evaluation_version", EVALUATION_VERSION)
            eid, uid = row.get("exp_id"), row.get("run_uid")
            require(isinstance(eid, str) and parse_exp_id(eid) > 0 and isinstance(uid, str) and uid,
                    "Ledger record missing a valid exp_id or run_uid")
            require(eid not in ids and uid not in uids, f"Duplicate ledger identity at {eid}")
            require(isinstance(row.get("status"), str) and row["status"] in VALID_STATUSES
                    and isinstance(row.get("metrics"), dict),
                    f"Invalid status or metrics at {eid}")
            if row["status"] == "completed":
                metric = row.get("primary_metric")
                require(isinstance(metric, str) and is_finite_number(row["metrics"].get(metric)),
                        f"Missing or invalid completed primary metric at {eid}")
            ids.add(eid)
            uids.add(uid)
        return rows

    def load_amendments(self) -> list[dict[str, Any]]:
        """Load append-only post-hoc amendment records."""
        rows = read_jsonl(self.amendments_file)
        for row in rows:
            check_formats(row)
            require(isinstance(row.get("target_exp_id"), str) and isinstance(row.get("updates"), dict),
                    "Invalid amendment record")
        return rows

    def load_sync_state(self) -> dict[str, dict[str, Any]]:
        """Load sync_state.json mapping run_uid -> MLflow sync metadata."""
        if not self.sync_state_file.is_file():
            return {}
        data = json.loads(self.sync_state_file.read_text(encoding="utf-8"))
        require(isinstance(data, dict) and all(isinstance(v, dict) for v in data.values()),
                "Invalid MLflow sync state. Restore it before writing.")
        return data

    def update_sync_state(self, run_uid: str, state_patch: Mapping[str, Any]) -> dict[str, Any]:
        """Atomically merge sync state for a single run_uid."""
        return self.batch_update_sync_state({run_uid: state_patch})[run_uid]

    def batch_update_sync_state(
        self,
        patches: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Atomically merge multiple run_uid sync states in a single file write."""
        if not patches:
            return {}
        with workspace_lock(self.workspace_root):
            self.load_records(merge_sync_state=False)
            state = self.load_sync_state()
            ts = now_iso()
            updated: dict[str, dict[str, Any]] = {}
            for run_uid, patch in patches.items():
                if not run_uid:
                    continue
                current = dict(state.get(run_uid, {}))
                current.update(dict(patch))
                current["updated_at"] = ts
                state[run_uid] = current
                updated[run_uid] = current
            atomic_write_json(self.sync_state_file, state)
            return updated

    def load_records(
        self,
        *,
        apply_amendments: bool = True,
        merge_sync_state: bool = True,
    ) -> list[dict[str, Any]]:
        """Load records with optional non-destructive amendments and sync state overlay."""
        records = [copy.deepcopy(r) for r in self.load_raw_records()]
        if apply_amendments:
            amendments = self.load_amendments()
            by_exp = {r.get("exp_id"): r for r in records if r.get("exp_id")}
            for amend in amendments:
                target_id = amend.get("target_exp_id")
                target = by_exp.get(target_id)
                require(target is not None, f"Missing amendment target: {target_id}")
                updates = amend.get("updates") or {}
                if isinstance(updates, Mapping):
                    for key, value in updates.items():
                        if key in IMMUTABLE_AMENDMENT_KEYS:
                            continue
                        target[key] = copy.deepcopy(value)
                target.setdefault("_amendments", []).append(
                    {
                        "timestamp": amend.get("timestamp"),
                        "reason": amend.get("reason", ""),
                        "fields": sorted(updates.keys()) if isinstance(updates, Mapping) else [],
                    }
                )

        if any(r.get("protocol_digest") for r in records):
            versions = Protocol(self.workspace_root).state["versions"]
            for r in records:
                version = versions.get(r.get("protocol_id"))
                if r.get("protocol_digest"):
                    require(version and version.get("digest") == r["protocol_digest"],
                            f"Missing or mismatched protocol state for {r['exp_id']}")
                    if r.get("verified_baseline") and not r.get("is_multiseed_summary"):
                        evidence = version.get("candidates", {}).get(str(r.get("seed")), {})
                        require(evidence.get("run_uid") == r["run_uid"]
                                and evidence.get("score") == r["metrics"].get(r["primary_metric"])
                                and evidence.get("trial") == r.get("trial_digest")
                                and evidence.get("group") == r.get("evaluation_context"),
                                f"Baseline differs from approved evidence for {r['exp_id']}")
                    r["protocol_status"] = version["status"]
                    if version["status"] == "invalidated" and r["status"] == "completed":
                        r.update(status="invalid", error_type="ProtocolInvalidated",
                                 error_message=version["reason"], verdict=None)

        if merge_sync_state:
            sync_state = self.load_sync_state()
            for r in records:
                run_uid = r.get("run_uid")
                if run_uid and run_uid in sync_state:
                    s = sync_state[run_uid]
                    if s.get("mlflow_run_id"):
                        r["mlflow_run_id"] = s["mlflow_run_id"]
                    if s.get("mlflow_experiment_id"):
                        r["mlflow_experiment_id"] = s["mlflow_experiment_id"]
                    if s.get("sync_status"):
                        r["sync_status"] = s["sync_status"]
                    if s.get("mlflow_run_url"):
                        r["mlflow_run_url"] = s["mlflow_run_url"]
        return records

    def get_record(
        self,
        *,
        exp_id: str | None = None,
        run_uid: str | None = None,
        apply_amendments: bool = True,
        merge_sync_state: bool = True,
    ) -> dict[str, Any] | None:
        """Look up a single record by exp_id or run_uid."""
        for r in self.load_records(
            apply_amendments=apply_amendments, merge_sync_state=merge_sync_state
        ):
            if exp_id and r.get("exp_id") == exp_id:
                return r
            if run_uid and r.get("run_uid") == run_uid:
                return r
        return None

    def commit_record(
        self,
        payload: Mapping[str, Any],
        *,
        is_baseline: bool = False,
        validate_parent: bool = True,
        _evaluation: Protocol | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically assign exp_id, judge verdict within comparability group, and append.

        Idempotent on `run_uid`: if a record with the same `run_uid` already exists,
        returns `(existing_record, False)` without appending a duplicate line.
        """
        run_uid = str(payload.get("run_uid") or generate_run_uid())
        default_min_delta = float(self.config.get("verdict", {}).get("min_delta", 0.0))

        with workspace_lock(self.workspace_root):
            records = self.load_records(apply_amendments=True, merge_sync_state=False)
            state = self.load_sync_state()

            for existing in records:
                if existing.get("run_uid") == run_uid:
                    require(existing.get("protocol_digest") == payload.get("protocol_digest"), "Run UID collision")
                    return existing, False

            managed = required(self.workspace_root) or _evaluation is not None
            verified = False
            if managed:
                live = Protocol(self.workspace_root).admit(False, allow_pending=is_baseline)
                require(payload.get("protocol_digest") == live.fingerprint, "Unverified protocol or changed during training")
                if payload.get("is_multiseed_summary"):
                    require(_evaluation is not None and not is_baseline, "Use the multi-seed aggregator")
                    members = [r for r in records if r["exp_id"] in payload["member_exp_ids"]]
                    verified = all(r.get("verified_baseline") for r in members)
                elif is_baseline:
                    evidence = live.entry["candidates"].get(str(payload.get("seed")), {})
                    require(digest(payload) == evidence.get("hash"), "Baseline must match approved candidate")
                    verified = True
                else:
                    require(_evaluation is not None, "Use ExperimentTracker.log_predictions")
                    trial = check_run(live, records, payload["model"], payload["params"], payload["seed"],
                                      payload.get("modules"), payload["resources"], False)
                    require(trial == payload["trial_digest"] and context(payload) == payload["evaluation_context"],
                            "Run controls changed during training")
            else:
                require(not payload.get("protocol_digest"), "Missing protocol state")

            parent_id = payload.get("parent_id") or None
            parent_record = resolve_parent(records, parent_id, validate=validate_parent)

            status = str(payload.get("status") or "completed").lower()
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid experiment status: {status!r}")

            primary_metric = str(payload.get("primary_metric") or "val_metric")
            higher_is_better = bool(payload.get("higher_is_better", True))
            valid_metrics, invalid_metrics = sanitize_metrics(payload.get("metrics"))

            error_type = str(payload.get("error_type") or "")
            error_message = str(payload.get("error_message") or "")
            error_stage = str(payload.get("error_stage") or "")

            if status == "completed":
                if primary_metric in invalid_metrics:
                    status = "invalid"
                    error_type = error_type or "NonFinitePrimaryMetric"
                    error_message = error_message or (
                        f"Primary metric '{primary_metric}' is non-finite: "
                        f"{invalid_metrics[primary_metric]}"
                    )
                    error_stage = error_stage or "validation"
                elif primary_metric not in valid_metrics:
                    status = "invalid"
                    error_type = error_type or "MissingPrimaryMetric"
                    error_message = error_message or (
                        f"Primary metric '{primary_metric}' is missing from reported metrics."
                    )
                    error_stage = error_stage or "validation"

            graph_fields = module_fields(payload.get("modules"), payload.get("split_digest"),
                                         payload.get("parameter_count"), payload.get("parameter_range"),
                                         require_split=not managed)
            comparability, group_key, group_label = build_comparability_profile(
                {
                    **dict(payload),
                    "primary_metric": primary_metric,
                    "higher_is_better": higher_is_better,
                }
            )

            next_num = max((parse_exp_id(r.get("exp_id")) for r in records), default=0) + 1
            exp_id = format_exp_id(next_num)

            verdict: str | None = None
            improved = False
            baseline_id: str | None = None
            delta_baseline: float | None = None
            delta_parent: float | None = None
            min_delta = max(0.0, float(payload.get("min_delta", default_min_delta)))

            if status == "completed":
                score = valid_metrics[primary_metric]
                round_records = active_rounds(records).get(group_key, [])
                if managed:
                    require(verified or (round_records and round_records[0].get("verified_baseline")),
                            "Register the corresponding verified baseline before comparing results")
                    require(not (is_baseline and round_records), "This protocol already has a baseline")
                if is_baseline or not round_records:
                    verdict = "baseline"
                    baseline_id = exp_id
                    delta_baseline = 0.0
                    improved = False
                else:
                    base_rec = round_records[0]
                    baseline_id = base_rec.get("exp_id")
                    base_score = float(base_rec["metrics"][primary_metric])
                    prev_scores = [float(r["metrics"][primary_metric]) for r in round_records]
                    best_prev = max(prev_scores) if higher_is_better else min(prev_scores)
                    improved = improves(score, best_prev, higher_is_better, min_delta)
                    verdict = "keep" if improved else "discard"
                    delta_baseline = round(score - base_score, 10)

                if (parent_record is not None and parent_record.get("status") == "completed"
                        and parent_record.get("group_key") == group_key
                        and parent_record.get("baseline_id") == baseline_id):
                    p_metrics = parent_record.get("metrics") or {}
                    if (
                        parent_record.get("primary_metric") == primary_metric
                        and is_finite_number(p_metrics.get(primary_metric))
                    ):
                        delta_parent = round(score - float(p_metrics[primary_metric]), 10)

            sensitive_keys = self.config.get("artifacts", {}).get("sensitive_param_keys")
            sanitized_params = sanitize_dict(payload.get("params") or {}, sensitive_keys=sensitive_keys)

            is_ablation = bool(payload.get("is_ablation", False))
            is_formal_paper = bool(payload.get("is_formal_paper", False))
            retention_reason = str(payload.get("retention_reason") or "")
            retain_checkpoint = bool(payload.get("retain_checkpoint", False)) or is_ablation or is_formal_paper
            protected = bool(payload.get("protected", False)) or retain_checkpoint

            if is_formal_paper and not retention_reason:
                retention_reason = "formal_paper"
            elif is_ablation and not retention_reason:
                retention_reason = "ablation_study"

            sync_status = str(payload.get("sync_status") or "pending_sync")
            mlflow_run_id = str(payload.get("mlflow_run_id") or "")
            mlflow_experiment_id = str(payload.get("mlflow_experiment_id") or "")
            mlflow_run_url = str(payload.get("mlflow_run_url") or "")

            project = str(payload.get("project") or comparability["project_id"])
            record: dict[str, Any] = {
                **FORMATS,
                "framework_version": FRAMEWORK_VERSION,
                **graph_fields,
                "exp_id": exp_id,
                "run_uid": run_uid,
                "project_id": comparability["project_id"],
                "project": project,
                "experiment": str(payload.get("experiment") or "Default"),
                "batch_id": str(payload.get("batch_id") or ""),
                "parent_id": parent_id,
                "baseline_id": baseline_id,
                "model": str(payload.get("model") or payload.get("model_name") or "unspecified"),
                "dataset": comparability["dataset"],
                "dataset_version": comparability["dataset_version"],
                "split_name": comparability["split_name"],
                "split_digest": comparability["split_digest"],
                "task_type": comparability["task_type"],
                "protocol_id": comparability["protocol_id"],
                "training_budget": comparability["training_budget"],
                "sampling_strategy": comparability["sampling_strategy"],
                "seed_strategy": comparability["seed_strategy"],
                "seed": payload.get("seed"),
                "comparability": comparability,
                "group_key": group_key,
                "group_label": group_label,
                "hypothesis": str(payload.get("hypothesis") or ""),
                "change": str(payload.get("change") or ""),
                "params": sanitized_params,
                "metrics": valid_metrics,
                "invalid_metrics": invalid_metrics,
                "primary_metric": primary_metric,
                "higher_is_better": higher_is_better,
                "min_delta": min_delta,
                "best_epoch": payload.get("best_epoch"),
                "status": status,
                "verdict": verdict,
                "improved": improved,
                "delta_baseline": delta_baseline,
                "delta_parent": delta_parent,
                "is_multiseed_summary": bool(payload.get("is_multiseed_summary", False)),
                "seed_summary": payload.get("seed_summary"),
                "member_exp_ids": list(payload.get("member_exp_ids") or []),
                "analysis": str(payload.get("analysis") or ""),
                "next_step": str(payload.get("next_step") or ""),
                "notes": str(payload.get("notes") or ""),
                "error_type": error_type,
                "error_message": error_message,
                "error_stage": error_stage,
                "start_time": str(payload.get("start_time") or now_iso()),
                "end_time": str(payload.get("end_time") or now_iso()),
                "duration_sec": (
                    round(float(payload["duration_sec"]), 4)
                    if payload.get("duration_sec") is not None
                    else None
                ),
                "timestamp": now_iso(),
                "git_commit": str(payload.get("git_commit") or "no-git"),
                "git_dirty": bool(payload.get("git_dirty", False)),
                "code_digest": str(payload.get("code_digest") or ""),
                "checkpoint_path": str(payload.get("checkpoint_path") or ""),
                "retain_checkpoint": retain_checkpoint,
                "retention_reason": retention_reason,
                "protected": protected,
                "is_ablation": is_ablation,
                "is_formal_paper": is_formal_paper,
                "depends_on_checkpoints": list(payload.get("depends_on_checkpoints") or []),
                "result_path": (f"{payload['run_dir']}/result.json" if managed and is_baseline
                                else str(payload.get("result_path") or "")),
                "run_dir": str(payload.get("run_dir") or ""),
                "mlflow_run_id": mlflow_run_id,
                "mlflow_experiment_id": mlflow_experiment_id,
                "mlflow_run_url": mlflow_run_url,
                "sync_status": sync_status,
                "imported": bool(payload.get("imported", False)),
                "source_ref": str(payload.get("source_ref") or ""),
            }

            if managed:
                record.update(verified_baseline=verified, protocol_digest=live.fingerprint,
                              evaluation_version=EVALUATION_VERSION,
                              trial_digest=payload.get("trial_digest"), resources=payload.get("resources", {}),
                              evaluation_context=payload.get("evaluation_context"))
            append_jsonl(self.ledger_file, record)

            # Mirror initial sync state cleanly without blocking ledger append.
            if sync_status or mlflow_run_id:
                state[run_uid] = {
                    "exp_id": exp_id,
                    "mlflow_run_id": mlflow_run_id,
                    "mlflow_experiment_id": mlflow_experiment_id,
                    "mlflow_run_url": mlflow_run_url,
                    "sync_status": sync_status,
                    "updated_at": now_iso(),
                }
                atomic_write_json(self.sync_state_file, state)

            return record, True

    def add_amendment(
        self,
        target_exp_id: str,
        updates: Mapping[str, Any],
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Append a non-destructive amendment without modifying original ledger rows."""
        filtered = {
            k: copy.deepcopy(v)
            for k, v in updates.items()
            if k not in IMMUTABLE_AMENDMENT_KEYS
        }
        if not filtered:
            raise ValueError("Amendment contains no mutable fields.")

        with workspace_lock(self.workspace_root):
            records = self.load_records()
            target = next((r for r in records if r.get("exp_id") == target_exp_id), None)
            if target is None:
                raise ValueError(f"Experiment not found for amendment: {target_exp_id}")
            if target.get("protocol_digest"):
                require(set(filtered) <= {"notes", "analysis", "next_step", "status", "retain_checkpoint",
                                          "protected", "retention_reason"}, "Cannot amend frozen evaluation facts")
                require("status" not in filtered or filtered["status"] == "invalid",
                        "A frozen result can only be marked invalid")

            amendment = {
                **FORMATS, "framework_version": FRAMEWORK_VERSION,
                "amendment_id": f"amend_{generate_run_uid()}",
                "target_exp_id": target_exp_id,
                "timestamp": now_iso(),
                "reason": reason,
                "updates": filtered,
            }
            append_jsonl(self.amendments_file, amendment)
            return amendment

    def aggregate_multiseed(
        self,
        exp_ids: Sequence[str],
        *,
        run_uid: str | None = None,
        change: str = "",
        hypothesis: str = "",
        parent_id: str | None = None,
        is_baseline: bool = False,
        notes: str = "",
        is_formal_paper: bool = False,
        retain_checkpoint: bool = False,
        retention_reason: str = "",
    ) -> tuple[dict[str, Any], bool]:
        """Aggregate multiple completed single-seed runs into a comparable summary record."""
        if not exp_ids:
            raise ValueError("exp_ids must not be empty.")
        records = self.load_records()
        by_id = {r["exp_id"]: r for r in records}
        members: list[dict[str, Any]] = []
        for eid in exp_ids:
            rec = by_id.get(eid)
            if rec is None:
                raise ValueError(f"Experiment not found: {eid}")
            if rec.get("status") != "completed":
                raise ValueError(f"Cannot aggregate non-completed experiment {eid} ({rec.get('status')})")
            pm = rec.get("primary_metric")
            if not is_finite_number((rec.get("metrics") or {}).get(pm)):
                raise ValueError(f"Experiment {eid} lacks finite primary metric '{pm}'")
            members.append(rec)

        ref = members[0]
        live = None
        if required(self.workspace_root) or ref.get("protocol_digest"):
            live = Protocol(self.workspace_root).admit(False)
            require(all(m.get("protocol_digest") == live.fingerprint and m["model"] == ref["model"]
                        and m.get("trial_digest") == ref.get("trial_digest") and not m["is_multiseed_summary"]
                        and m.get("evaluation_context") == ref["evaluation_context"] for m in members),
                    "Summary requires matching protocol, model and training configuration")
            require(len({m["seed"] for m in members}) == len(members) >= live.spec["statistics"]["min_runs"],
                    "Insufficient distinct seeds")
        check_fields = (
            "project_id",
            "dataset",
            "dataset_version",
            "split_name",
            "split_digest",
            "task_type",
            "protocol_id",
            "primary_metric",
            "higher_is_better",
            "training_budget",
            "sampling_strategy",
        )
        for m in members[1:]:
            diffs = [f for f in check_fields if m.get(f) != ref.get(f)]
            if ref.get("modules") is not None or m.get("modules") is not None:
                diffs.extend(k for k in ("model", "modules", "parameter_count", "parameter_range")
                             if m.get(k) != ref.get(k))
                if m["comparability"].get("custom_group") != ref["comparability"].get("custom_group"):
                    diffs.append("custom_group")
            if diffs:
                raise ValueError(
                    f"Incompatible experiments for multi-seed summary ({m['exp_id']} vs {ref['exp_id']}): {diffs}"
                )

        metric_keys = sorted({k for m in members for k in (m.get("metrics") or {}).keys()})
        summary_stats: dict[str, dict[str, Any]] = {}
        mean_metrics: dict[str, float] = {}
        for key in metric_keys:
            vals = [
                float(m["metrics"][key])
                for m in members
                if key in (m.get("metrics") or {}) and is_finite_number(m["metrics"][key])
            ]
            if not vals:
                continue
            mean_v = statistics.fmean(vals)
            std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
            if not (math.isfinite(mean_v) and math.isfinite(std_v)):
                continue
            mean_metrics[key] = mean_v
            summary_stats[key] = {
                "mean": mean_v,
                "std": std_v,
                "n_valid": len(vals),
                "min": min(vals),
                "max": max(vals),
            }

        seeds = [m.get("seed") if m.get("seed") is not None else m["exp_id"] for m in members]
        seed_label = "multi:" + ",".join(str(s) for s in sorted(seeds, key=lambda x: str(x)))
        summary_payload = {
            **{k: ref[k] for k in ("modules", "parameter_count", "parameter_range") if k in ref},
            "custom_group": (ref.get("comparability") or {}).get("custom_group", ""),
            "run_uid": run_uid or f"multiseed_{generate_run_uid()}",
            "project_id": ref["project_id"],
            "project": ref["project"],
            "experiment": ref["experiment"],
            "parent_id": parent_id,
            "model": ref["model"],
            "dataset": ref["dataset"],
            "dataset_version": ref["dataset_version"],
            "split_name": ref["split_name"],
            "split_digest": ref["split_digest"],
            "task_type": ref["task_type"],
            "protocol_id": ref["protocol_id"],
            "training_budget": ref["training_budget"],
            "sampling_strategy": ref["sampling_strategy"],
            "seed_strategy": seed_label,
            "hypothesis": hypothesis or ref.get("hypothesis", ""),
            "change": change or f"Multi-seed summary ({', '.join(exp_ids)})",
            "params": ref.get("params", {}),
            "metrics": mean_metrics,
            "primary_metric": ref["primary_metric"],
            "higher_is_better": ref["higher_is_better"],
            "status": "completed",
            "is_multiseed_summary": True,
            "seed_summary": summary_stats,
            "member_exp_ids": list(exp_ids),
            "notes": notes,
            "is_formal_paper": is_formal_paper,
            "retain_checkpoint": retain_checkpoint,
            "retention_reason": retention_reason,
            "git_commit": ref.get("git_commit", "no-git"),
            "code_digest": ref.get("code_digest", ""),
            "sync_status": "pending_sync",
        }
        if live:
            summary_payload.update(protocol_digest=live.fingerprint, min_delta=ref["min_delta"],
                                   evaluation_context=ref["evaluation_context"], trial_digest=ref["trial_digest"])
        return self.commit_record(summary_payload, is_baseline=is_baseline, _evaluation=live)
