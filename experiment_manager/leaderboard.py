"""Auto-generated Markdown leaderboard (`LEADERBOARD.md`) rebuilt purely from local records."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

from .lineage import has_relationships
from .registry import ExperimentRegistry, active_rounds
from .utils import atomic_write_text, is_finite_number, resolve_workspace_root


def _cell(value: Any) -> str:
    text = " ".join(str(value if value is not None else "").splitlines())
    return text.replace("|", r"\|")


def _link_file(label: str, path_str: str | None) -> str:
    if not path_str:
        return label
    normalized = path_str.replace("\\", "/")
    return f"[{label}]({quote(normalized, safe='/:._-')})"


def _fmt_metric_value(record: Mapping[str, Any], metric_name: str) -> str:
    metrics = record.get("metrics") or {}
    if metric_name not in metrics or not is_finite_number(metrics[metric_name]):
        return "—"
    if record.get("is_multiseed_summary"):
        stats = (record.get("seed_summary") or {}).get(metric_name)
        if isinstance(stats, Mapping):
            mean = float(stats["mean"])
            std = float(stats["std"])
            n_valid = int(stats["n_valid"])
            return f"{mean:.4f} ± {std:.4f} (n={n_valid})"
    return f"{float(metrics[metric_name]):.4f}"


def _fmt_delta(delta: Any) -> str:
    if not is_finite_number(delta):
        return "—"
    return f"{float(delta):+.4f}"


def _mlflow_link(record: Mapping[str, Any], tracking_uri: str | None = None) -> str:
    url = str(record.get("mlflow_run_url") or "")
    if not url and tracking_uri and record.get("mlflow_experiment_id") and record.get("mlflow_run_id"):
        url = (
            f"{tracking_uri.rstrip('/')}/#/experiments/"
            f"{record['mlflow_experiment_id']}/runs/{record['mlflow_run_id']}"
        )
    if url:
        short_id = str(record.get("mlflow_run_id") or "run")[:8]
        return f"[`{short_id}`]({url})"
    status = record.get("sync_status") or ""
    if status == "pending_sync":
        return "`pending_sync`"
    return "—"


def _build_rounds(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group valid completed experiments by comparability group (latest baseline round)."""
    return [
        {"group_key": key, "group_label": rows[0].get("group_label") or key,
         "primary_metric": rows[0]["primary_metric"],
         "higher_is_better": bool(rows[0].get("higher_is_better", True)), "rows": rows}
        for key, rows in active_rounds(records).items()
    ]


def render_leaderboard(
    records: Sequence[Mapping[str, Any]],
    workspace_root: str | Path | None = None,
    tracking_uri: str | None = None,
    *,
    compact: bool = False,
) -> str:
    """Render concise, agent- and human-readable Markdown leaderboard."""
    updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = len(records)

    status_counts = {
        "completed": 0,
        "failed": 0,
        "interrupted": 0,
        "invalid": 0,
        "running": 0,
    }
    verdict_counts = {"baseline": 0, "keep": 0, "discard": 0}
    pending_sync = 0
    projects: set[str] = set()

    for r in records:
        st = str(r.get("status") or "unknown")
        if st in status_counts:
            status_counts[st] += 1
        v = r.get("verdict")
        if v in verdict_counts:
            verdict_counts[v] += 1
        if r.get("sync_status") != "synced":
            pending_sync += 1
        if r.get("project"):
            projects.add(str(r["project"]))

    rounds = _build_rounds(records)
    rebuild = "research rebuild" if compact else "python scripts/rebuild_dashboard.py"
    graph = "EXPERIMENT_GRAPH.md" if compact else "EXPERIMENT_TREE.md"
    graph_query = "research graph" if compact else "python scripts/query_experiments.py --graph"
    show_graph = not compact or has_relationships(records)

    lines: list[str] = [
        "# 实验看板 (EXPERIMENT LEADERBOARD)",
        "",
        f"> 自动生成于 `{updated}` · 请勿手工编辑，可通过 `{rebuild}` 完整重建。",
        "",
        "## 1. 总览",
        "",
        "| 总实验数 | 可比组数 | 项目数 | Completed | Baseline | Keep | Discard | Failed | Interrupted | Invalid | 待补传 MLflow |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {total} | {len(rounds)} | {len(projects)} | {status_counts['completed']} | "
            f"{verdict_counts['baseline']} | {verdict_counts['keep']} | {verdict_counts['discard']} | "
            f"{status_counts['failed']} | {status_counts['interrupted']} | {status_counts['invalid']} | "
            f"{pending_sync} |"
        ),
        "",
    ]

    if not records:
        lines += [
            "## 2. 当前状态",
            "",
            "当前正式实验账本为空（`0` 条记录）。新项目请先验收评测协议并冻结候选基线。",
            "",
            "- 查看快速上手：[docs/quickstart.md](docs/quickstart.md)",
            "- 查看评测状态：运行 `python scripts/evaluation.py status`。",
            "- 体验基线验收：运行 `python examples/demo_evaluation.py`（使用临时项目和合成预测）。",
            "",
        ]
        return "\n".join(lines)

    # Overview table of best per comparability group.
    lines += [
        "## 2. 各可比组当前最优",
        "",
        "| 可比组 | Baseline | 最优实验 | 主指标 | 最优值 | Δ Baseline | 有效运行数 | 结果文件 | MLflow |",
        "|---|---|---|---|---:|---:|---:|---|---|",
    ]
    for grp in rounds:
        pm = grp["primary_metric"]
        higher = grp["higher_is_better"]
        rows = grp["rows"]
        ranked = sorted(rows, key=lambda x: float(x["metrics"][pm]), reverse=higher)
        base, best = rows[0], ranked[0]
        delta_base = float(best["metrics"][pm]) - float(base["metrics"][pm])
        lines.append(
            f"| {_cell(grp['group_label'])} | {base['exp_id']} | **{best['exp_id']}** | "
            f"`{_cell(pm)}` | {_fmt_metric_value(best, pm)} | {_fmt_delta(delta_base)} | "
            f"{len(rows)} | {_link_file('result', best.get('result_path'))} | "
            f"{_mlflow_link(best, tracking_uri)} |"
        )
    lines.append("")

    # Per-group Top 5 + Baseline tables (keep concise: max 3 secondary metrics).
    lines += ["## 3. 各组 Top 5 与 Baseline", ""]
    for grp in rounds:
        pm = grp["primary_metric"]
        higher = grp["higher_is_better"]
        rows = grp["rows"]
        ranked = sorted(rows, key=lambda x: float(x["metrics"][pm]), reverse=higher)
        base, best = rows[0], ranked[0]

        secondary_candidates = [
            k
            for r in rows
            for k in (r.get("metrics") or {}).keys()
            if k != pm and not k.startswith("system/") and not k.startswith("train_")
        ]
        # Prefer val_ metrics when choosing concise columns.
        secondary_unique = list(dict.fromkeys(secondary_candidates))
        secondary_unique.sort(key=lambda k: (0 if k.startswith("val_") else 1, k))
        secondary = secondary_unique[:3]

        lines += [
            f"### {_cell(grp['group_label'])}",
            "",
            f"当前最优 **{best['exp_id']}**（`{pm}` = {_fmt_metric_value(best, pm)}），"
            f"基线 `{base['exp_id']}`，本轮共 {len(rows)} 次有效运行。",
            "",
            "| 排名 | 实验 | 模型 | 判定 | 主指标 (`" + _cell(pm) + "`) | Δ Base | Δ Parent | "
            + (" | ".join(map(_cell, secondary)) + " | " if secondary else "")
            + "核心改动 | MLflow |",
            "|---:|---|---|---|---:|---:|---:|"
            + ("---:|" * len(secondary))
            + "---|---|",
        ]
        for idx, r in enumerate(ranked, 1):
            if idx > 5 and r is not base:
                continue
            exp_cell = _link_file(r["exp_id"], r.get("result_path"))
            if r.get("modules") is not None:
                exp_cell += " · " + _cell("+".join(r["modules"]) or "∅")
            sec_cells = (
                " | ".join(_fmt_metric_value(r, k) for k in secondary) + " | "
                if secondary
                else ""
            )
            lines.append(
                f"| {idx} | {exp_cell} | {_cell(r.get('model', '—'))} | {r.get('verdict') or '—'} | "
                f"{_fmt_metric_value(r, pm)} | {_fmt_delta(r.get('delta_baseline'))} | "
                f"{_fmt_delta(r.get('delta_parent'))} | {sec_cells}"
                f"{_cell(r.get('change', ''))} | {_mlflow_link(r, tracking_uri)} |"
            )
        if show_graph and base.get("modules") is not None:
            lines += ["", f"[单模块对照图与下一轮建议]({graph}) · "
                      f"`{graph_query} {base['exp_id']}`"]
        lines.append("")

    # Recent 10 experiments.
    lines += [
        "## 4. 最近 10 次实验",
        "",
        "| 实验 | 状态 | 判定 | 父实验 | 模型 | 主指标 | Δ Base | Git | 假设 / 改动 | 结果 | MLflow |",
        "|---|---|---|---|---|---|---:|---|---|---|---|",
    ]
    for r in reversed(records[-10:]):
        pm = str(r.get("primary_metric") or "")
        pm_text = f"`{_cell(pm)}`={_fmt_metric_value(r, pm)}" if pm else "—"
        desc = " / ".join(filter(None, [r.get("hypothesis"), r.get("change")]))
        if r.get("status") in {"failed", "interrupted", "invalid"} and r.get("error_message"):
            desc = f"{desc} [err: {r['error_message']}]".strip()
        lines.append(
            f"| {_link_file(r['exp_id'], r.get('result_path'))} | {r.get('status')} | "
            f"{r.get('verdict') or '—'} | {r.get('parent_id') or '—'} | {_cell(r.get('model', '—'))} | "
            f"{pm_text} | {_fmt_delta(r.get('delta_baseline'))} | `{_cell(r.get('git_commit', 'no-git'))}` | "
            f"{_cell(desc)} | {_link_file('file', r.get('result_path'))} | {_mlflow_link(r, tracking_uri)} |"
        )
    lines.append("")

    # Recent failed / interrupted / invalid experiments.
    non_ok = [r for r in records if r.get("status") in {"failed", "interrupted", "invalid"}]
    lines += ["## 5. 最近失败 / 中断 / 无效实验", ""]
    if not non_ok:
        lines += ["暂无失败、中断或无效实验。", ""]
    else:
        lines += [
            "| 实验 | 状态 | 阶段 | 错误类型 | 原因 | 改动 | 结果/日志 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in reversed(non_ok[-10:]):
            lines.append(
                f"| {r['exp_id']} | {r.get('status')} | {_cell(r.get('error_stage') or '—')} | "
                f"`{_cell(r.get('error_type') or '—')}` | {_cell(r.get('error_message') or '—')} | "
                f"{_cell(r.get('change') or '—')} | {_link_file('result', r.get('result_path'))} |"
            )
        lines.append("")

    return "\n".join(lines)


def write_leaderboard(
    registry: ExperimentRegistry | None = None,
    *,
    workspace_root: str | Path | None = None,
    tracking_uri: str | None = None,
) -> Path:
    """Rebuild and atomically write LEADERBOARD.md inside workspace_root."""
    reg = registry or ExperimentRegistry(workspace_root=workspace_root)
    uri = tracking_uri or reg.config.get("mlflow", {}).get("tracking_uri")
    records = reg.load_records(apply_amendments=True, merge_sync_state=True)
    target = resolve_workspace_root(reg.workspace_root) / "LEADERBOARD.md"
    if reg.layout.compact and not records:
        return target
    content = render_leaderboard(records, workspace_root=reg.workspace_root, tracking_uri=uri,
                                 compact=reg.layout.compact)
    return atomic_write_text(target, content)
