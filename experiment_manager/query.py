"""Agent-friendly experiment query interface and CLI formatting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .lineage import analyze_lineage
from .module_graph import module_graphs, render_graph
from .registry import ExperimentRegistry, active_rounds
from .utils import configure_utf8_console, is_finite_number, parse_exp_id, resolve_workspace_root


class ExperimentQuery:
    """Fast structured lookup over experiments.jsonl for AI Agents and researchers."""

    def __init__(self, workspace_root: str | Path | None = None) -> None:
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.registry = ExperimentRegistry(workspace_root=self.workspace_root)

    def _load(self) -> list[dict[str, Any]]:
        return self.registry.load_records(apply_amendments=True, merge_sync_state=True)

    def best(
        self,
        *,
        group: str | None = None,
        model: str | None = None,
        dataset: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for gkey, rows in active_rounds(self._load()).items():
            r = rows[0]
            if group and group.lower() not in str(r.get("group_label") or "").lower() and group.lower() not in str(r.get("group_key") or "").lower():
                continue
            if dataset and dataset.lower() not in str(r.get("dataset") or "").lower():
                continue
            if model:
                rows = [item for item in rows if model.lower() in str(item.get("model") or "").lower()]
                if not rows:
                    continue
            pm = rows[0]["primary_metric"]
            higher = bool(rows[0].get("higher_is_better", True))
            best_rec = (
                max(rows, key=lambda x: float(x["metrics"][pm]))
                if higher
                else min(rows, key=lambda x: float(x["metrics"][pm]))
            )
            results.append(
                {
                    "group_label": rows[0].get("group_label", gkey),
                    "baseline_id": r.get("exp_id"),
                    "count": len(rows),
                    "best": best_rec,
                }
            )
        return results

    def recent(self, n: int = 10) -> list[dict[str, Any]]:
        records = self._load()
        if n <= 0:
            return []
        return list(reversed(records[-n:]))

    def get_by_id(self, exp_id: str) -> dict[str, Any] | None:
        return self.registry.get_record(exp_id=exp_id)

    def graph(self, exp_id: str) -> dict[str, Any]:
        graphs = module_graphs(self._load(), exp_id)
        if not graphs:
            raise ValueError(f"No module graph for {exp_id}. Record modules and a valid baseline first.")
        return graphs[0]

    def compare(self, exp_ids: Sequence[str]) -> dict[str, Any]:
        records = self._load()
        by_id = {r["exp_id"]: r for r in records}
        selected: list[dict[str, Any]] = []
        missing: list[str] = []
        for eid in exp_ids:
            rec = by_id.get(eid)
            if rec is None:
                missing.append(eid)
            else:
                selected.append(rec)
        if missing:
            raise ValueError(f"Experiment(s) not found: {', '.join(missing)}")
        if len(selected) < 2:
            raise ValueError("compare requires at least 2 experiment IDs.")

        ref = selected[0]
        comp_fields = (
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
            "seed_strategy",
        )
        differences: list[str] = []
        for f in comp_fields:
            vals = {json.dumps(r.get(f), sort_keys=True, ensure_ascii=False) for r in selected}
            if len(vals) > 1:
                differences.append(f)
        for field in ("custom_group", "graph_model", "parameter_range", "protocol_digest"):
            if len({json.dumps((r.get("comparability") or {}).get(field)) for r in selected}) > 1:
                differences.append(field)
        if any(r.get("modules") is not None for r in selected):
            if len({r.get("baseline_id") for r in selected}) > 1:
                differences.append("baseline_id")
            if any(r.get("status") != "completed" for r in selected):
                differences.append("status")

        all_param_keys = sorted({k for r in selected for k in (r.get("params") or {}).keys()})
        param_diff: dict[str, dict[str, Any]] = {}
        param_shared: dict[str, Any] = {}
        for k in all_param_keys:
            row = {r["exp_id"]: (r.get("params") or {}).get(k) for r in selected}
            distinct = {json.dumps(v, sort_keys=True, ensure_ascii=False) for v in row.values()}
            if len(distinct) > 1:
                param_diff[k] = row
            else:
                param_shared[k] = row[ref["exp_id"]]

        all_metric_keys = sorted({k for r in selected for k in (r.get("metrics") or {}).keys()})
        metric_comparison: dict[str, dict[str, Any]] = {}
        for k in all_metric_keys:
            base_val = (ref.get("metrics") or {}).get(k)
            entry: dict[str, Any] = {}
            for r in selected:
                val = (r.get("metrics") or {}).get(k)
                delta = None
                if not differences and is_finite_number(val) and is_finite_number(base_val):
                    delta = round(float(val) - float(base_val), 10)
                entry[r["exp_id"]] = {"value": val, "delta_vs_first": delta}
            metric_comparison[k] = entry

        return {
            "reference_id": ref["exp_id"],
            "comparable": len(differences) == 0,
            "comparability_differences": differences,
            "experiments": [
                {
                    "exp_id": r["exp_id"],
                    "model": r.get("model"),
                    "modules": r.get("modules"),
                    "parameter_count": r.get("parameter_count"),
                    "status": r.get("status"),
                    "verdict": r.get("verdict"),
                    "change": r.get("change"),
                    "hypothesis": r.get("hypothesis"),
                    "primary_metric": r.get("primary_metric"),
                    "primary_value": (r.get("metrics") or {}).get(r.get("primary_metric", "")),
                    "delta_baseline": r.get("delta_baseline"),
                    "delta_parent": r.get("delta_parent"),
                }
                for r in selected
            ],
            "param_diff": param_diff,
            "param_shared_count": len(param_shared),
            "metric_comparison": metric_comparison,
        }

    def filter_runs(
        self,
        *,
        verdict: str | None = None,
        status: str | None = None,
        model: str | None = None,
        dataset: str | None = None,
        group: str | None = None,
        keyword: str | None = None,
        pending_sync: bool = False,
        failed_only: bool = False,
    ) -> list[dict[str, Any]]:
        records = self._load()
        out: list[dict[str, Any]] = []
        kw = keyword.lower() if keyword else None
        for r in records:
            if verdict and str(r.get("verdict") or "").lower() != verdict.lower():
                continue
            if status and str(r.get("status") or "").lower() != status.lower():
                continue
            if failed_only and r.get("status") not in {"failed", "interrupted", "invalid"}:
                continue
            if pending_sync and r.get("sync_status") == "synced":
                continue
            if model and model.lower() not in str(r.get("model") or "").lower():
                continue
            if dataset and dataset.lower() not in str(r.get("dataset") or "").lower():
                continue
            if group and group.lower() not in str(r.get("group_label") or "").lower() and group.lower() not in str(r.get("group_key") or "").lower():
                continue
            if kw:
                haystack = " ".join(
                    str(r.get(k) or "")
                    for k in ("exp_id", "model", "dataset", "hypothesis", "change", "analysis", "next_step", "notes", "error_message")
                ).lower()
                if kw not in haystack:
                    continue
            out.append(r)
        return out

    def lineage(self, exp_id: str) -> dict[str, Any]:
        records = self._load()
        info = analyze_lineage(records)
        by_id = info["by_id"]
        if exp_id not in by_id:
            raise ValueError(f"Experiment not found: {exp_id}")

        # Trace ancestors safely (stopping on cycle).
        ancestors: list[dict[str, Any]] = []
        seen: set[str] = {exp_id}
        cur_parent = by_id[exp_id].get("parent_id")
        while cur_parent:
            pid = str(cur_parent)
            if pid in seen or pid not in by_id:
                break
            seen.add(pid)
            ancestors.append(by_id[pid])
            cur_parent = by_id[pid].get("parent_id")
        ancestors.reverse()

        children_map = info["children"]
        direct_children = [by_id[cid] for cid in children_map.get(exp_id, [])]

        descendants: list[dict[str, Any]] = []
        visited_desc: set[str] = {exp_id}

        def _collect(nid: str) -> None:
            for cid in sorted(children_map.get(nid, []), key=parse_exp_id):
                if cid in visited_desc:
                    continue
                visited_desc.add(cid)
                descendants.append(by_id[cid])
                _collect(cid)

        _collect(exp_id)

        related_ids = {exp_id, *(r["exp_id"] for r in ancestors), *(r["exp_id"] for r in descendants)}
        anomalies = {
            "missing_parents": [m for m in info["missing_parents"] if m["exp_id"] in related_ids],
            "cycles": [c for c in info["cycles"] if any(n in related_ids for n in c)],
        }

        return {
            "target": by_id[exp_id],
            "ancestors": ancestors,
            "direct_children": direct_children,
            "descendants": descendants,
            "anomalies": anomalies,
        }


def _brief_line(r: Mapping[str, Any]) -> str:
    pm = str(r.get("primary_metric") or "")
    val = (r.get("metrics") or {}).get(pm)
    val_str = f"{float(val):.4f}" if is_finite_number(val) else "N/A"
    db = r.get("delta_baseline")
    db_str = f"{float(db):+.4f}" if is_finite_number(db) else "—"
    tag = r.get("verdict") if r.get("status") == "completed" and r.get("verdict") else r.get("status")
    modules = f"modules={r['modules']} | " if r.get("modules") is not None else ""
    return (
        f"{r['exp_id']} | {tag} | model={r.get('model')} | "
        f"{modules}{pm}={val_str} (Δbase={db_str}) | parent={r.get('parent_id') or '—'} | "
        f"{r.get('change') or ''}"
    )


def format_query_human(mode: str, payload: Any) -> str:
    if mode == "graph":
        return render_graph(payload)
    if mode == "best":
        if not payload:
            return "No completed experiments found."
        lines = ["=== Best per Comparability Group ==="]
        for grp in payload:
            lines.append(f"\n[{grp['group_label']}] (n={grp['count']}, baseline={grp['baseline_id']})")
            lines.append("  " + _brief_line(grp["best"]))
        return "\n".join(lines)

    if mode == "single":
        if payload is None:
            return "Experiment not found."
        r = payload
        pm = str(r.get("primary_metric") or "")
        lines = [
            f"=== {r['exp_id']} ({r.get('run_uid')}) ===",
            f"Project/Exp : {r.get('project')} / {r.get('experiment')}",
            f"Model/Data  : {r.get('model')} | {r.get('dataset')}@{r.get('dataset_version')} ({r.get('split_name')}, digest={r.get('split_digest')})",
            f"Protocol    : {r.get('protocol_id')} | task={r.get('task_type')} | budget={r.get('training_budget')} | sample={r.get('sampling_strategy')} | seed={r.get('seed_strategy')}",
            f"Lineage     : parent={r.get('parent_id') or '—'} | baseline={r.get('baseline_id') or '—'}",
            f"Status      : {r.get('status')} | verdict={r.get('verdict') or '—'} | Δbase={r.get('delta_baseline')} | Δparent={r.get('delta_parent')}",
            f"Primary     : {pm} = {(r.get('metrics') or {}).get(pm)} ({'↑' if r.get('higher_is_better') else '↓'})",
            f"Hypothesis  : {r.get('hypothesis') or '—'}",
            f"Change      : {r.get('change') or '—'}",
            f"Params      : {json.dumps(r.get('params') or {}, ensure_ascii=False)}",
            f"Metrics     : {json.dumps(r.get('metrics') or {}, ensure_ascii=False)}",
            f"Analysis    : {r.get('analysis') or '—'}",
            f"Next step   : {r.get('next_step') or '—'}",
            f"Result/Ckpt : result={r.get('result_path') or '—'} | ckpt={r.get('checkpoint_path') or '—'} (retain={r.get('retain_checkpoint')}, reason={r.get('retention_reason') or '—'})",
            f"MLflow      : sync={r.get('sync_status')} | run_id={r.get('mlflow_run_id') or '—'} | url={r.get('mlflow_run_url') or '—'}",
            f"Git/Code    : {r.get('git_commit')} | code_digest={r.get('code_digest') or '—'}",
        ]
        if r.get("modules") is not None:
            lines.append(f"Modules     : {r['modules']} | parameter_count={r.get('parameter_count')}")
        if r.get("error_message"):
            lines.append(f"Error       : [{r.get('error_type')}] ({r.get('error_stage')}) {r.get('error_message')}")
        return "\n".join(lines)

    if mode == "compare":
        c = payload
        lines = [
            f"=== Comparison (ref={c['reference_id']}) ===",
            f"Comparable  : {'YES' if c['comparable'] else 'NO — differences: ' + ', '.join(c['comparability_differences'])}",
            "",
            "Experiments:",
        ]
        for exp in c["experiments"]:
            modules = f"modules={exp['modules']} | " if exp.get("modules") is not None else ""
            lines.append(
                f"  - {exp['exp_id']} | model={exp['model']} | {exp['verdict'] or exp['status']} | "
                f"{modules}{exp['primary_metric']}={exp['primary_value']} | change={exp['change']}"
            )
        lines.append("\nChanged Params:")
        if not c["param_diff"]:
            lines.append("  (none)")
        else:
            for k, row in c["param_diff"].items():
                vals = ", ".join(f"{eid}={v}" for eid, v in row.items())
                lines.append(f"  - {k}: {vals}")
        lines.append("\nMetrics (delta vs " + c["reference_id"] + "):")
        for k, row in c["metric_comparison"].items():
            vals = ", ".join(
                f"{eid}={v['value']:.4f}" + (f" ({v['delta_vs_first']:+.4f})" if is_finite_number(v["delta_vs_first"]) else "")
                if is_finite_number(v["value"])
                else f"{eid}=—"
                for eid, v in row.items()
            )
            lines.append(f"  - {k}: {vals}")
        return "\n".join(lines)

    if mode == "lineage":
        l = payload
        target = l["target"]
        lines = [f"=== Lineage for {target['exp_id']} ==="]
        lines.append("\nAncestors:")
        if not l["ancestors"]:
            lines.append("  (root)")
        else:
            for a in l["ancestors"]:
                lines.append("  " + _brief_line(a))
        lines.append("\nTarget:")
        lines.append("  * " + _brief_line(target))
        lines.append("\nDescendants:")
        if not l["descendants"]:
            lines.append("  (none)")
        else:
            for d in l["descendants"]:
                lines.append("  " + _brief_line(d))
        if l["anomalies"]["missing_parents"] or l["anomalies"]["cycles"]:
            lines.append(f"\nAnomalies: {json.dumps(l['anomalies'], ensure_ascii=False)}")
        return "\n".join(lines)

    # Default list mode
    if not payload:
        return "No matching experiments found."
    return "\n".join(_brief_line(r) for r in payload)


def build_query_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query research experiment history (human or JSON).")
    parser.add_argument("--workspace", default=None, help="Workspace root directory (defaults to project root).")
    parser.add_argument("--best", action="store_true", help="Show current best experiment per comparability group.")
    parser.add_argument("--recent", type=int, default=None, help="Show N most recent experiments.")
    parser.add_argument("--id", dest="exp_id", default=None, help="Inspect full details for one experiment ID.")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare two or more experiment IDs.")
    parser.add_argument("--verdict", default=None, help="Filter by verdict (baseline|keep|discard).")
    parser.add_argument("--status", default=None, help="Filter by status (completed|failed|interrupted|invalid).")
    parser.add_argument("--model", default=None, help="Filter by model name substring.")
    parser.add_argument("--dataset", default=None, help="Filter by dataset name substring.")
    parser.add_argument("--group", default=None, help="Filter by comparability group substring.")
    parser.add_argument("--keyword", default=None, help="Search across hypothesis, change, analysis, notes, errors.")
    parser.add_argument("--lineage", default=None, help="Show ancestors and descendants for an experiment ID.")
    parser.add_argument("--graph", metavar="EXP_ID", help="Single-module comparisons and proposals in this baseline round.")
    parser.add_argument("--failed", action="store_true", help="Show only failed/interrupted/invalid runs.")
    parser.add_argument("--pending-sync", action="store_true", help="Show only runs pending MLflow sync.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON for AI Agents.")
    return parser


def run_query_cli(argv: Sequence[str] | None = None) -> int:
    configure_utf8_console()
    parser = build_query_parser()
    args = parser.parse_args(argv)
    q = ExperimentQuery(workspace_root=args.workspace)

    try:
        if args.graph:
            mode = "graph"
            data = q.graph(args.graph)
        elif args.best:
            mode = "best"
            data = q.best(group=args.group, model=args.model, dataset=args.dataset)
        elif args.exp_id:
            mode = "single"
            data = q.get_by_id(args.exp_id)
        elif args.compare:
            mode = "compare"
            data = q.compare(args.compare)
        elif args.lineage:
            mode = "lineage"
            data = q.lineage(args.lineage)
        elif args.recent is not None:
            mode = "list"
            data = q.recent(args.recent)
        elif any(
            [
                args.verdict,
                args.status,
                args.model,
                args.dataset,
                args.group,
                args.keyword,
                args.failed,
                args.pending_sync,
            ]
        ):
            mode = "list"
            data = q.filter_runs(
                verdict=args.verdict,
                status=args.status,
                model=args.model,
                dataset=args.dataset,
                group=args.group,
                keyword=args.keyword,
                pending_sync=args.pending_sync,
                failed_only=args.failed,
            )
        else:
            mode = "list"
            data = q.recent(10)
    except ValueError as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"Error: {exc}")
        return 1

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(format_query_human(mode, data))
    return 0
