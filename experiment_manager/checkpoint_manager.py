"""Safe model checkpoint lifecycle management (dry-run by default)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .registry import ExperimentRegistry
from .utils import (
    check_path_safety,
    format_bytes,
    is_finite_number,
    load_tracking_config,
    resolve_workspace_root,
    to_workspace_relative_path,
)


class CheckpointManager:
    """Separates experiment verdicts from checkpoint retention with strict safety guards."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.config = dict(config) if config is not None else load_tracking_config(self.workspace_root)
        ckpt_cfg = self.config.get("checkpoint", {})
        self.allowed_dirs = {str(d).strip("/\\").lower() for d in ckpt_cfg.get("allowed_dirs", ["runs", "checkpoints"])}
        self.allowed_extensions = {str(e).lower() for e in ckpt_cfg.get("allowed_extensions", [".pt", ".pth", ".ckpt", ".bin", ".safetensors"])}
        self.defer_pending_sync = bool(ckpt_cfg.get("defer_pending_sync", True))
        self.dry_run_default = bool(ckpt_cfg.get("dry_run_default", True))

    def validate_deletable_file(self, raw_path: str | Path) -> tuple[bool, str, Path | None]:
        """Validate a single checkpoint file is strictly safe to delete.

        Guards:
        - Must exist and be a regular file (never a directory)
        - Must contain zero symlinks on target or intermediate path components
        - Must resolve strictly inside workspace_root
        - Must live under an allowed top-level directory (`runs`, `checkpoints`)
        - Must have a recognized weight file suffix (`.pt`, `.pth`, `.ckpt`, etc.)
        """
        safe, reason, resolved = check_path_safety(raw_path, self.workspace_root)
        if not safe or resolved is None:
            return False, reason, resolved

        if not resolved.exists():
            return False, "missing", resolved

        if not resolved.is_file():
            return False, "blocked_directory", resolved

        try:
            rel = resolved.relative_to(self.workspace_root)
        except ValueError:
            return False, "blocked_outside_workspace", resolved

        if not rel.parts or rel.parts[0].lower() not in self.allowed_dirs:
            return False, f"blocked_outside_allowed_dir:{rel.parts[0] if rel.parts else ''}", resolved

        if resolved.suffix.lower() not in self.allowed_extensions:
            return False, f"blocked_extension:{resolved.suffix}", resolved

        return True, "ok", resolved

    def _group_best_ids(self, records: Sequence[Mapping[str, Any]]) -> set[str]:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in records:
            if r.get("status") != "completed":
                continue
            pm = r.get("primary_metric")
            if not pm or not is_finite_number((r.get("metrics") or {}).get(pm)):
                continue
            gkey = str(r.get("group_key") or "default")
            if r.get("verdict") == "baseline":
                grouped[gkey] = [r]
            else:
                grouped[gkey].append(r)

        best_ids: set[str] = set()
        for rows in grouped.values():
            if not rows:
                continue
            pm = rows[0]["primary_metric"]
            higher = bool(rows[0].get("higher_is_better", True))
            best = max(rows, key=lambda x: float(x["metrics"][pm])) if higher else min(
                rows, key=lambda x: float(x["metrics"][pm])
            )
            best_ids.add(str(best["exp_id"]))
        return best_ids

    def _protection_reasons(
        self,
        record: Mapping[str, Any],
        *,
        best_ids: set[str],
        downstream_parents: set[str],
        downstream_ckpt_refs: set[str],
        shared_protected_paths: set[str],
    ) -> list[str]:
        reasons: list[str] = []
        exp_id = str(record.get("exp_id") or "")
        verdict = record.get("verdict")
        status = record.get("status")
        norm_ckpt = to_workspace_relative_path(record.get("checkpoint_path"), self.workspace_root)

        if verdict == "baseline":
            reasons.append("baseline")
        if exp_id in best_ids:
            reasons.append("group_best")
        if record.get("is_formal_paper"):
            reasons.append("formal_paper")
        if record.get("is_ablation"):
            reasons.append("ablation_study")
        if record.get("retain_checkpoint") or record.get("protected") or record.get("retention_reason"):
            detail = str(record.get("retention_reason") or "").strip()
            reasons.append(f"explicit_retain:{detail}" if detail else "explicit_retain")
        if exp_id in downstream_parents:
            reasons.append("downstream_parent_dependency")
        if exp_id in downstream_ckpt_refs or (norm_ckpt and norm_ckpt in downstream_ckpt_refs):
            reasons.append("downstream_checkpoint_dependency")
        if norm_ckpt and norm_ckpt in shared_protected_paths:
            reasons.append("shared_checkpoint_protected")
        if self.defer_pending_sync and record.get("sync_status") == "pending_sync":
            reasons.append("pending_sync_deferred")
        if status != "completed" or verdict != "discard":
            if status != "completed":
                reasons.append(f"non_completed_status:{status}")
            elif verdict == "keep":
                reasons.append("kept_verdict")
            elif verdict is None:
                reasons.append("no_verdict")
        return reasons

    def audit(
        self,
        records: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Classify every recorded checkpoint as candidate, protected, blocked, or missing."""
        if records is None:
            records = ExperimentRegistry(self.workspace_root, self.config).load_records(
                apply_amendments=True, merge_sync_state=True
            )

        best_ids = self._group_best_ids(records)
        downstream_parents = {
            str(r["parent_id"]) for r in records if r.get("parent_id")
        }
        downstream_ckpt_refs: set[str] = set()
        for r in records:
            for dep in r.get("depends_on_checkpoints") or []:
                dep_s = str(dep)
                downstream_ckpt_refs.add(dep_s)
                downstream_ckpt_refs.add(to_workspace_relative_path(dep_s, self.workspace_root))

        # First pass: detect shared checkpoint paths used by any non-discard/protected run.
        path_owners: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in records:
            raw_ckpt = r.get("checkpoint_path")
            if raw_ckpt:
                norm = to_workspace_relative_path(raw_ckpt, self.workspace_root)
                path_owners[norm].append(r)

        shared_protected_paths: set[str] = set()
        for norm, owners in path_owners.items():
            if len(owners) > 1:
                for owner in owners:
                    if (
                        owner.get("verdict") in {"baseline", "keep"}
                        or owner.get("retain_checkpoint")
                        or owner.get("protected")
                        or owner.get("is_ablation")
                        or owner.get("is_formal_paper")
                        or str(owner.get("exp_id")) in best_ids
                        or str(owner.get("exp_id")) in downstream_parents
                    ):
                        shared_protected_paths.add(norm)
                        break

        candidates: list[dict[str, Any]] = []
        protected: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        seen_candidate_paths: set[str] = set()
        reclaimable_bytes = 0

        for r in records:
            raw_ckpt = str(r.get("checkpoint_path") or "").strip()
            if not raw_ckpt:
                continue

            exp_id = str(r.get("exp_id") or "")
            reasons = self._protection_reasons(
                r,
                best_ids=best_ids,
                downstream_parents=downstream_parents,
                downstream_ckpt_refs=downstream_ckpt_refs,
                shared_protected_paths=shared_protected_paths,
            )

            # Check path safety even for protected entries so policy issues are visible.
            safe, safe_reason, resolved = self.validate_deletable_file(raw_ckpt)
            size_bytes = 0
            if resolved is not None and safe_reason == "ok" and resolved.is_file():
                try:
                    size_bytes = resolved.stat().st_size
                except OSError:
                    size_bytes = 0

            entry = {
                "exp_id": exp_id,
                "model": r.get("model", ""),
                "status": r.get("status"),
                "verdict": r.get("verdict"),
                "checkpoint_path": raw_ckpt,
                "size_bytes": size_bytes,
                "size_human": format_bytes(size_bytes),
                "reasons": reasons,
                "safety_check": safe_reason,
            }

            if reasons:
                protected.append(entry)
                continue

            if not safe:
                if safe_reason == "missing":
                    missing.append(entry)
                else:
                    entry["blocked_reason"] = safe_reason
                    blocked.append(entry)
                continue

            canonical = str(resolved).lower()
            if canonical in seen_candidate_paths:
                continue
            seen_candidate_paths.add(canonical)
            entry["resolved_path"] = str(resolved)
            entry["reasons"] = ["exploratory_discard_unprotected"]
            candidates.append(entry)
            reclaimable_bytes += size_bytes

        return {
            "workspace_root": str(self.workspace_root),
            "candidates": candidates,
            "protected": protected,
            "blocked": blocked,
            "missing": missing,
            "reclaimable_bytes": reclaimable_bytes,
            "reclaimable_human": format_bytes(reclaimable_bytes),
        }

    def clean(
        self,
        *,
        dry_run: bool | None = None,
        execute: bool = False,
        confirm_delete: bool = False,
        records: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Audit and optionally delete ONLY verified unprotected discard weight files.

        Safety default: always runs in dry-run preview mode unless caller explicitly
        passes `dry_run=False, execute=True, confirm_delete=True`.
        Never uses recursive directory deletion (`rmtree`).
        """
        report = self.audit(records=records)
        effective_dry_run = self.dry_run_default if dry_run is None else dry_run
        allow_delete = (not effective_dry_run) and execute and confirm_delete

        deleted: list[dict[str, Any]] = []
        delete_errors: list[dict[str, Any]] = []

        if allow_delete:
            for item in report["candidates"]:
                safe, reason, resolved = self.validate_deletable_file(item["checkpoint_path"])
                if not safe or resolved is None:
                    delete_errors.append(
                        {"exp_id": item["exp_id"], "path": item["checkpoint_path"], "error": reason}
                    )
                    continue
                try:
                    resolved.unlink()
                    deleted.append(
                        {
                            "exp_id": item["exp_id"],
                            "path": item["checkpoint_path"],
                            "size_bytes": item["size_bytes"],
                        }
                    )
                except OSError as exc:
                    delete_errors.append(
                        {"exp_id": item["exp_id"], "path": item["checkpoint_path"], "error": str(exc)}
                    )

        report["mode"] = "execute" if allow_delete else "dry_run"
        report["deleted"] = deleted
        report["deleted_count"] = len(deleted)
        report["deleted_bytes"] = sum(d["size_bytes"] for d in deleted)
        report["deleted_human"] = format_bytes(report["deleted_bytes"])
        report["delete_errors"] = delete_errors
        return report
