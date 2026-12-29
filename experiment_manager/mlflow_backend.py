"""Pure-stdlib MLflow Tracking REST API v2.0 client with offline resilience and idempotent backfill.

Using REST v2.0 exclusively keeps training environments 100% free of `mlflow` package
dependencies and avoids version mismatches between client envs and the MLflow server.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .registry import ExperimentRegistry
from .utils import (
    flatten_params,
    is_finite_number,
    is_safe_artifact,
    load_tracking_config,
    now_ms,
    resolve_workspace_root,
)

_STATUS_MAP = {
    "running": "RUNNING",
    "completed": "FINISHED",
    "failed": "FAILED",
    "interrupted": "KILLED",
    "invalid": "FAILED",
}


def _escape_mlflow_filter_value(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def _iso_to_ms(value: str | None) -> int:
    if not value:
        return now_ms()
    try:
        from datetime import datetime

        return int(datetime.fromisoformat(value).timestamp() * 1000)
    except Exception:
        return now_ms()


class MLflowBackend:
    """Single-transport MLflow Tracking REST v2.0 backend with safe artifact filtering."""

    def __init__(
        self,
        tracking_uri: str | None = None,
        *,
        workspace_root: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
        backend_mode: str | None = None,  # Deprecated compatibility argument; always uses REST.
    ) -> None:
        del backend_mode
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.config = dict(config) if config is not None else load_tracking_config(self.workspace_root)
        mlf_cfg = self.config.get("mlflow", {})
        self.tracking_uri = (
            tracking_uri or str(mlf_cfg.get("tracking_uri") or "http://127.0.0.1:5000")
        ).rstrip("/")
        self.connect_timeout = float(mlf_cfg.get("connect_timeout_sec", 1.5))
        self.request_timeout = float(mlf_cfg.get("request_timeout_sec", 10.0))

    @property
    def mode(self) -> str:
        """Transport mode (always 'rest')."""
        return "rest"

    def build_run_url(self, experiment_id: str, run_id: str) -> str:
        return f"{self.tracking_uri}/#/experiments/{experiment_id}/runs/{run_id}"

    # ------------------------------------------------------------------
    # Low-level HTTP helpers (stdlib only)
    # ------------------------------------------------------------------
    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.tracking_uri}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.request_timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"MLflow REST {method} {path} HTTP {exc.code}: {err_body}") from exc

    def _upload_bytes(self, url_path: str, data: bytes, timeout: float | None = None) -> None:
        url = f"{self.tracking_uri}{url_path}"
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/octet-stream"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=timeout or self.request_timeout) as resp:
            resp.read()

    # ------------------------------------------------------------------
    # Core tracking operations
    # ------------------------------------------------------------------
    def check_health(self, timeout: float | None = None) -> bool:
        """Fast reachability check so offline servers never stall training."""
        t = timeout if timeout is not None else self.connect_timeout
        for path in ("/health", "/api/2.0/mlflow/experiments/search?max_results=1"):
            url = f"{self.tracking_uri}{path}"
            try:
                with urllib.request.urlopen(url, timeout=t) as resp:
                    if 200 <= resp.status < 300:
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and path == "/health":
                    continue
                return False
            except Exception:
                return False
        return False

    def get_or_create_experiment(self, experiment_name: str) -> str:
        try:
            res = self._request_json(
                "GET",
                "/api/2.0/mlflow/experiments/get-by-name",
                params={"experiment_name": experiment_name},
            )
            exp = res.get("experiment")
            if exp is not None:
                return str(exp["experiment_id"])
        except RuntimeError as exc:
            if "RESOURCE_DOES_NOT_EXIST" not in str(exc) and "HTTP 404" not in str(exc):
                raise
        created = self._request_json(
            "POST", "/api/2.0/mlflow/experiments/create", {"name": experiment_name}
        )
        return str(created["experiment_id"])

    def _normalize_run(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        info = raw.get("info") or {}
        data = raw.get("data") or {}
        return {
            "run_id": info.get("run_id"),
            "experiment_id": info.get("experiment_id"),
            "artifact_uri": info.get("artifact_uri"),
            "status": info.get("status"),
            "run_name": info.get("run_name"),
            "params": {p["key"]: p["value"] for p in (data.get("params") or [])},
            "tags": {t["key"]: t["value"] for t in (data.get("tags") or [])},
            "metrics": {m["key"]: m["value"] for m in (data.get("metrics") or [])},
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        try:
            res = self._request_json("GET", "/api/2.0/mlflow/runs/get", params={"run_id": run_id})
            return self._normalize_run(res["run"])
        except Exception:
            return None

    def find_run_by_uid(
        self,
        experiment_id: str,
        project_id: str,
        run_uid: str,
    ) -> dict[str, Any] | None:
        esc_proj = _escape_mlflow_filter_value(project_id)
        esc_uid = _escape_mlflow_filter_value(run_uid)
        res = self._request_json(
            "POST",
            "/api/2.0/mlflow/runs/search",
            {
                "experiment_ids": [experiment_id],
                "filter": f"tags.project_id = '{esc_proj}' and tags.run_uid = '{esc_uid}'",
                "max_results": 5,
            },
        )
        runs = res.get("runs") or []
        return self._normalize_run(runs[0]) if runs else None

    def start_run(
        self,
        *,
        experiment_name: str,
        run_name: str,
        tags: Mapping[str, Any],
        params: Mapping[str, Any] | None = None,
        start_time_ms: int | None = None,
    ) -> tuple[str, str]:
        exp_id = self.get_or_create_experiment(experiment_name)
        ts = start_time_ms if start_time_ms is not None else now_ms()
        tag_items = [{"key": str(k), "value": str(v)[:5000]} for k, v in tags.items() if v is not None]
        res = self._request_json(
            "POST",
            "/api/2.0/mlflow/runs/create",
            {
                "experiment_id": exp_id,
                "run_name": run_name,
                "start_time": ts,
                "tags": tag_items,
            },
        )
        run_id = str(res["run"]["info"]["run_id"])
        if params:
            sensitive = self.config.get("artifacts", {}).get("sensitive_param_keys")
            flat = flatten_params(params, sensitive_keys=sensitive)
            self.log_batch_items(run_id, params=flat)
        return exp_id, run_id

    def log_batch_items(
        self,
        run_id: str,
        *,
        metrics: Sequence[tuple[str, float, int, int]] = (),
        params: Mapping[str, str] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        """Send chunks respecting MLflow REST limits (<=500 metrics, <=100 params/tags)."""
        metric_items = [
            {"key": str(k), "value": float(v), "timestamp": int(ts), "step": int(step)}
            for k, v, ts, step in metrics
            if is_finite_number(v)
        ]
        param_items = [
            {"key": str(k), "value": str(v)[:500]} for k, v in (params or {}).items()
        ]
        tag_items = [
            {"key": str(k), "value": str(v)[:5000]} for k, v in (tags or {}).items()
        ]

        for i in range(0, len(metric_items), 500):
            self._request_json(
                "POST",
                "/api/2.0/mlflow/runs/log-batch",
                {"run_id": run_id, "metrics": metric_items[i : i + 500]},
            )
        for i in range(0, len(param_items), 100):
            self._request_json(
                "POST",
                "/api/2.0/mlflow/runs/log-batch",
                {"run_id": run_id, "params": param_items[i : i + 100]},
            )
        for i in range(0, len(tag_items), 100):
            self._request_json(
                "POST",
                "/api/2.0/mlflow/runs/log-batch",
                {"run_id": run_id, "tags": tag_items[i : i + 100]},
            )

    def log_step_metrics(
        self,
        run_id: str,
        metrics: Mapping[str, Any],
        step: int,
        timestamp_ms: int | None = None,
    ) -> None:
        ts = timestamp_ms if timestamp_ms is not None else now_ms()
        items = [
            (str(k), float(v), ts, int(step))
            for k, v in metrics.items()
            if is_finite_number(v)
        ]
        if items:
            self.log_batch_items(run_id, metrics=items)

    def get_logged_metric_steps(self, run_id: str, key: str) -> set[int]:
        steps: set[int] = set()
        page_token: str | None = None
        try:
            while True:
                query: dict[str, Any] = {"run_id": run_id, "metric_key": key}
                if page_token:
                    query["page_token"] = page_token
                res = self._request_json("GET", "/api/2.0/mlflow/metrics/get-history", params=query)
                for m in res.get("metrics") or []:
                    steps.add(int(m.get("step", 0)))
                page_token = res.get("next_page_token")
                if not page_token:
                    break
        except Exception:
            return steps
        return steps

    def list_artifact_names(self, run_id: str, path: str = "") -> set[str]:
        try:
            params: dict[str, Any] = {"run_id": run_id}
            if path:
                params["path"] = path
            res = self._request_json("GET", "/api/2.0/mlflow/artifacts/list", params=params)
            return {
                Path(str(f.get("path", ""))).name
                for f in (res.get("files") or [])
                if not f.get("is_dir")
            }
        except Exception:
            return set()

    def log_safe_artifact(
        self,
        run_id: str,
        local_path: str | Path,
        artifact_path: str | None = None,
        *,
        existing_names: set[str] | None = None,
    ) -> tuple[bool, str]:
        """Upload artifact ONLY if it passes safety policy (no weights, no secrets, size limit)."""
        p = Path(local_path)
        allowed, reason = is_safe_artifact(p, self.config)
        if not allowed:
            return False, reason
        if existing_names is not None and p.name in existing_names:
            return False, "already_uploaded"

        run = self.get_run(run_id) or {}
        artifact_uri = str(run.get("artifact_uri") or "")
        rel = f"{artifact_path.strip('/')}/{p.name}" if artifact_path else p.name
        if artifact_uri.startswith("mlflow-artifacts:/"):
            base = artifact_uri[len("mlflow-artifacts:/") :].strip("/")
            quoted_rel = urllib.parse.quote(f"{base}/{rel}", safe="/")
        else:
            exp_id = str(run.get("experiment_id") or "0")
            quoted_rel = urllib.parse.quote(f"{exp_id}/{run_id}/artifacts/{rel}", safe="/")
        self._upload_bytes(f"/api/2.0/mlflow-artifacts/artifacts/{quoted_rel}", p.read_bytes())
        return True, "uploaded"

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str,
        end_time_ms: int | None = None,
        run_name: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {"run_id": run_id, "status": status}
        if end_time_ms is not None:
            payload["end_time"] = end_time_ms
        if run_name is not None:
            payload["run_name"] = run_name
        self._request_json("POST", "/api/2.0/mlflow/runs/update", payload)

    def finalize_run(
        self,
        run_id: str,
        *,
        run_name: str | None = None,
        final_metrics: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        status: str = "completed",
        end_time_ms: int | None = None,
        artifacts: Sequence[str | Path] = (),
        artifact_subdir: str | None = None,
    ) -> None:
        ts = end_time_ms if end_time_ms is not None else now_ms()
        metric_items = [
            (str(k), float(v), ts, 0)
            for k, v in (final_metrics or {}).items()
            if is_finite_number(v)
        ]
        tag_items = {str(k): str(v)[:5000] for k, v in (tags or {}).items() if v is not None}
        if metric_items or tag_items:
            self.log_batch_items(run_id, metrics=metric_items, tags=tag_items)

        existing = self.list_artifact_names(run_id, path=artifact_subdir or "") if artifacts else set()
        for art in artifacts:
            self.log_safe_artifact(
                run_id, art, artifact_path=artifact_subdir, existing_names=existing
            )

        self.update_run_status(
            run_id,
            status=_STATUS_MAP.get(status, "FINISHED"),
            end_time_ms=ts,
            run_name=run_name,
        )

    # ------------------------------------------------------------------
    # Idempotent backfill from local records (decoupled from amendments)
    # ------------------------------------------------------------------
    def _build_experiment_name(self, record: Mapping[str, Any]) -> str:
        project_id = str(record.get("project_id") or record.get("project") or "MyResearch")
        experiment = str(record.get("experiment") or "Default")
        return experiment if experiment.startswith(f"{project_id}/") else f"{project_id}/{experiment}"

    def _build_tags_from_record(self, record: Mapping[str, Any]) -> dict[str, str]:
        tags = {
            "project_id": str(record.get("project_id") or ""),
            "run_uid": str(record.get("run_uid") or ""),
            "exp_id": str(record.get("exp_id") or ""),
            "parent_id": str(record.get("parent_id") or ""),
            "baseline_id": str(record.get("baseline_id") or ""),
            "protocol_id": str(record.get("protocol_id") or ""),
            "batch_id": str(record.get("batch_id") or ""),
            "model": str(record.get("model") or ""),
            "dataset": str(record.get("dataset") or ""),
            "dataset_version": str(record.get("dataset_version") or ""),
            "split_name": str(record.get("split_name") or ""),
            "split_digest": str(record.get("split_digest") or ""),
            "task_type": str(record.get("task_type") or ""),
            "primary_metric": str(record.get("primary_metric") or ""),
            "higher_is_better": str(record.get("higher_is_better", True)),
            "status": str(record.get("status") or ""),
            "verdict": str(record.get("verdict") or ""),
            "hypothesis": str(record.get("hypothesis") or ""),
            "change": str(record.get("change") or ""),
            "git_commit": str(record.get("git_commit") or ""),
            "code_digest": str(record.get("code_digest") or ""),
            "retain_checkpoint": str(record.get("retain_checkpoint", False)),
            "retention_reason": str(record.get("retention_reason") or ""),
        }
        if record.get("protocol_digest"):
            tags["protocol_digest"] = record["protocol_digest"]
            tags["verified_baseline"] = str(record["verified_baseline"])
        for key in ("modules", "parameter_range", "parameter_count"):
            if key in record:
                tags[key] = json.dumps(record[key], ensure_ascii=False)
        for key in ("delta_baseline", "delta_parent", "best_epoch"):
            if record.get(key) is not None:
                tags[key] = str(record[key])
        return tags

    def _collect_local_run_data(self, record: Mapping[str, Any]) -> dict[str, Any]:
        run_dir_rel = str(record.get("run_dir") or "")
        run_dir = (self.workspace_root / run_dir_rel) if run_dir_rel else None
        if run_dir is not None and not run_dir.is_dir():
            run_dir = None

        step_records: list[dict[str, Any]] = []
        artifacts: list[Path] = []
        if run_dir is not None:
            train_log_json = run_dir / "train_log.json"
            train_log_jsonl = run_dir / "train_log.jsonl"
            if train_log_json.is_file():
                try:
                    loaded = json.loads(train_log_json.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        step_records = [x for x in loaded if isinstance(x, dict)]
                except (OSError, json.JSONDecodeError):
                    pass
            elif train_log_jsonl.is_file():
                for line in train_log_jsonl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict):
                                step_records.append(obj)
                        except json.JSONDecodeError:
                            pass

            for fname in ("config.json", "manifest.json", "train_log.json", "result.json", "train_log.md"):
                cand = run_dir / fname
                if cand.is_file():
                    artifacts.append(cand)

        return {"run_dir": run_dir, "step_records": step_records, "artifacts": artifacts}

    def sync_run_from_local(
        self,
        record: Mapping[str, Any],
        registry: ExperimentRegistry,
        *,
        dry_run: bool = False,
        defer_state_write: bool = False,
    ) -> dict[str, Any]:
        """Idempotently backfill one run to MLflow.

        Sync state is stored exclusively in `tracking/sync_state.json` (never polluting
        `experiments_amendments.jsonl`, which is reserved for research amendments).
        """
        exp_id_local = str(record.get("exp_id") or "")
        run_uid = str(record.get("run_uid") or "")
        project_id = str(record.get("project_id") or record.get("project") or "MyResearch")
        exp_name = self._build_experiment_name(record)
        run_name = f"{exp_id_local}__{record.get('model', 'model')}__{run_uid[:12]}"

        if dry_run:
            return {
                "exp_id": exp_id_local,
                "run_uid": run_uid,
                "experiment": exp_name,
                "action": "would_sync",
                "mlflow_run_id": record.get("mlflow_run_id") or "",
            }

        mlflow_exp_id = self.get_or_create_experiment(exp_name)
        sync_state = registry.load_sync_state().get(run_uid, {})
        existing_run = None
        candidate_run_id = sync_state.get("mlflow_run_id") or record.get("mlflow_run_id")
        if candidate_run_id:
            existing_run = self.get_run(str(candidate_run_id))
        if existing_run is None:
            existing_run = self.find_run_by_uid(mlflow_exp_id, project_id, run_uid)

        tags = self._build_tags_from_record(record)
        sensitive = self.config.get("artifacts", {}).get("sensitive_param_keys")
        all_params = flatten_params(record.get("params") or {}, sensitive_keys=sensitive)
        all_params.setdefault("model_name", str(record.get("model") or "unspecified"))
        all_params.setdefault("dataset", str(record.get("dataset") or ""))
        if record.get("seed") is not None:
            all_params.setdefault("seed", str(record["seed"]))

        created_run = False
        if existing_run is None:
            mlflow_exp_id, mlflow_run_id = self.start_run(
                experiment_name=exp_name,
                run_name=run_name,
                tags=tags,
                params=None,
                start_time_ms=_iso_to_ms(record.get("start_time")),
            )
            existing_params: dict[str, str] = {}
            created_run = True
        else:
            mlflow_run_id = str(existing_run["run_id"])
            mlflow_exp_id = str(existing_run["experiment_id"])
            existing_params = dict(existing_run.get("params") or {})

        missing_params = {k: v for k, v in all_params.items() if k not in existing_params}
        if missing_params:
            self.log_batch_items(mlflow_run_id, params=missing_params)

        local_data = self._collect_local_run_data(record)
        step_records: list[dict[str, Any]] = local_data["step_records"]
        step_record_keys: set[str] = {
            str(k)
            for entry in step_records
            for k, v in (entry.get("metrics") or {}).items()
            if is_finite_number(v)
        }

        final_metrics: dict[str, float] = {
            str(k): float(v)
            for k, v in (record.get("metrics") or {}).items()
            if is_finite_number(v)
        }
        pm = str(record.get("primary_metric") or "")
        if pm and pm in final_metrics:
            final_metrics[f"best_{pm}"] = final_metrics[pm]
        if is_finite_number(record.get("best_epoch")):
            final_metrics["best_epoch"] = float(record["best_epoch"])
        if is_finite_number(record.get("duration_sec")):
            final_metrics["duration_sec"] = float(record["duration_sec"])

        metric_keys_needed = set(step_record_keys) | set(final_metrics.keys())
        existing_steps: dict[str, set[int]] = {
            key: (set() if created_run else self.get_logged_metric_steps(mlflow_run_id, key))
            for key in metric_keys_needed
        }

        missing_metrics: list[tuple[str, float, int, int]] = []
        end_ms = _iso_to_ms(record.get("end_time"))
        for entry in step_records:
            step = int(entry.get("step", 0))
            ts = int(entry.get("timestamp_ms") or end_ms)
            for k, v in (entry.get("metrics") or {}).items():
                ks = str(k)
                if is_finite_number(v) and step not in existing_steps.get(ks, set()):
                    missing_metrics.append((ks, float(v), ts, step))
                    existing_steps.setdefault(ks, set()).add(step)

        for k, v in final_metrics.items():
            if k in step_record_keys:
                continue
            if 0 not in existing_steps.get(k, set()):
                missing_metrics.append((k, float(v), end_ms, 0))
                existing_steps.setdefault(k, set()).add(0)

        if missing_metrics:
            self.log_batch_items(mlflow_run_id, metrics=missing_metrics)

        self.log_batch_items(mlflow_run_id, tags=tags)

        uploaded_artifacts: list[str] = []
        skipped_artifacts: dict[str, str] = {}
        existing_art_names = set() if created_run else self.list_artifact_names(mlflow_run_id)
        for art_path in local_data["artifacts"]:
            ok, reason = self.log_safe_artifact(
                mlflow_run_id, art_path, existing_names=existing_art_names
            )
            if ok:
                uploaded_artifacts.append(art_path.name)
            else:
                skipped_artifacts[art_path.name] = reason

        self.update_run_status(
            mlflow_run_id,
            status=_STATUS_MAP.get(str(record.get("status") or "completed"), "FINISHED"),
            end_time_ms=end_ms,
            run_name=run_name,
        )

        run_url = self.build_run_url(mlflow_exp_id, mlflow_run_id)
        state_patch = {
            "exp_id": exp_id_local,
            "mlflow_run_id": mlflow_run_id,
            "mlflow_experiment_id": mlflow_exp_id,
            "mlflow_run_url": run_url,
            "sync_status": "synced",
        }
        if not defer_state_write:
            registry.update_sync_state(run_uid, state_patch)

        return {
            "exp_id": exp_id_local,
            "run_uid": run_uid,
            "experiment": exp_name,
            "action": "created" if created_run else "updated",
            "mlflow_run_id": mlflow_run_id,
            "mlflow_experiment_id": mlflow_exp_id,
            "mlflow_run_url": run_url,
            "params_uploaded": len(missing_params),
            "metric_points_uploaded": len(missing_metrics),
            "artifacts_uploaded": uploaded_artifacts,
            "artifacts_skipped": skipped_artifacts,
            "_sync_state_patch": state_patch,
        }

    def sync_all_pending(
        self,
        registry: ExperimentRegistry,
        *,
        run_uid: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Backfill pending/unsynced records and batch-commit sync_state.json once."""
        if not dry_run and not self.check_health():
            return {
                "ok": False,
                "error": f"MLflow server unreachable at {self.tracking_uri}",
                "tracking_uri": self.tracking_uri,
                "backend_mode": self.mode,
                "dry_run": dry_run,
                "synced_count": 0,
                "skipped_count": 0,
                "failed_count": 0,
                "synced": [],
                "failed": [],
            }

        records = registry.load_records(apply_amendments=True, merge_sync_state=True)
        targets: list[dict[str, Any]] = []
        skipped = 0
        for rec in records:
            if run_uid and rec.get("run_uid") != run_uid:
                continue
            if not run_uid and rec.get("sync_status") == "synced" and rec.get("mlflow_run_id"):
                skipped += 1
                continue
            targets.append(rec)

        synced: list[dict[str, Any]] = []
        failed: list[dict[str, str]] = []
        patches: dict[str, dict[str, Any]] = {}

        for rec in targets:
            try:
                res = self.sync_run_from_local(
                    rec, registry, dry_run=dry_run, defer_state_write=True
                )
                patch = res.pop("_sync_state_patch", None)
                if patch is not None:
                    patches[str(rec.get("run_uid") or "")] = patch
                synced.append(res)
            except Exception as exc:
                failed.append(
                    {
                        "exp_id": str(rec.get("exp_id") or ""),
                        "run_uid": str(rec.get("run_uid") or ""),
                        "error": str(exc),
                    }
                )

        if patches and not dry_run:
            registry.batch_update_sync_state(patches)

        if synced and not dry_run:
            from .leaderboard import write_leaderboard
            from .lineage import write_experiment_tree

            write_leaderboard(registry, tracking_uri=self.tracking_uri)
            write_experiment_tree(registry)

        return {
            "ok": len(failed) == 0,
            "tracking_uri": self.tracking_uri,
            "backend_mode": self.mode,
            "dry_run": dry_run,
            "synced_count": len(synced),
            "skipped_count": skipped,
            "failed_count": len(failed),
            "synced": synced,
            "failed": failed,
        }
