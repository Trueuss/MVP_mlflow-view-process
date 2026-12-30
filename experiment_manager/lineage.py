"""Experiment lineage analyzer and renderer (`EXPERIMENT_TREE.md`)."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .registry import ExperimentRegistry
from .module_graph import module_graphs, render_graph
from .utils import atomic_write_text, is_finite_number, parse_exp_id


def _sanitize_mermaid_label(text: str, max_len: int = 90) -> str:
    cleaned = " ".join(str(text).splitlines())
    cleaned = cleaned.replace('"', "'").replace("<", "&lt;").replace(">", "&gt;")
    cleaned = cleaned.replace("[", "(").replace("]", ")")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _short_text(text: str, max_len: int = 48) -> str:
    cleaned = " ".join(str(text or "").splitlines()).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _format_node_summary(record: Mapping[str, Any]) -> str:
    exp_id = record["exp_id"]
    change = _short_text(record.get("change") or record.get("model") or "unnamed", 42)
    pm = str(record.get("primary_metric") or "")
    metrics = record.get("metrics") or {}
    if pm and is_finite_number(metrics.get(pm)):
        metric_part = f"{pm}={float(metrics[pm]):.4f}"
    else:
        metric_part = f"{pm}=N/A" if pm else "N/A"

    status = str(record.get("status") or "completed")
    verdict = record.get("verdict")
    tag = str(verdict) if status == "completed" and verdict else status

    dp = record.get("delta_parent")
    delta_part = f" Δp={float(dp):+.4f}" if is_finite_number(dp) else ""
    return f"{exp_id} {change} | {metric_part} | {tag}{delta_part}"


def analyze_lineage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build adjacency graph and detect missing parents and reference cycles."""
    by_id: dict[str, Mapping[str, Any]] = {str(r["exp_id"]): r for r in records if r.get("exp_id")}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    missing_parents: list[dict[str, str]] = []

    ordered_ids = sorted(by_id.keys(), key=parse_exp_id)
    for exp_id in ordered_ids:
        rec = by_id[exp_id]
        parent_id = rec.get("parent_id")
        if not parent_id:
            roots.append(exp_id)
        elif parent_id not in by_id:
            missing_parents.append({"exp_id": exp_id, "missing_parent_id": str(parent_id)})
            roots.append(exp_id)
        else:
            children[str(parent_id)].append(exp_id)

    for parent_id in list(children.keys()):
        children[parent_id].sort(key=parse_exp_id)

    # 3-color DFS on parent pointers to detect cycles deterministically.
    # 0 = unvisited, 1 = visiting, 2 = done
    state: dict[str, int] = {eid: 0 for eid in ordered_ids}
    cycles: list[list[str]] = []
    seen_cycle_keys: set[tuple[str, ...]] = set()
    cycle_edges: set[tuple[str, str]] = set()

    for start in ordered_ids:
        if state[start] != 0:
            continue
        path: list[str] = []
        pos: dict[str, int] = {}
        cur: str | None = start
        while cur is not None and cur in by_id:
            if state[cur] == 1:
                idx = pos[cur]
                cyc = path[idx:] + [cur]
                canonical_nodes = cyc[:-1]
                # Rotate to smallest exp_id for deduplication
                min_i = min(range(len(canonical_nodes)), key=lambda i: canonical_nodes[i])
                key = tuple(canonical_nodes[min_i:] + canonical_nodes[:min_i])
                if key not in seen_cycle_keys:
                    seen_cycle_keys.add(key)
                    cycles.append(cyc)
                # Break back-edge so tree rendering terminates cleanly
                if path:
                    cycle_edges.add((cur, path[-1]))
                break
            if state[cur] == 2:
                break
            state[cur] = 1
            pos[cur] = len(path)
            path.append(cur)
            nxt = by_id[cur].get("parent_id")
            cur = str(nxt) if nxt and str(nxt) in by_id else None
        for node in path:
            state[node] = 2

    # Ensure disconnected cycle components still appear in text tree roots.
    reachable: set[str] = set()

    def _mark_reachable(node: str) -> None:
        if node in reachable:
            return
        reachable.add(node)
        for ch in children.get(node, []):
            if (node, ch) in cycle_edges:
                continue
            _mark_reachable(ch)

    for root in roots:
        _mark_reachable(root)
    for eid in ordered_ids:
        if eid not in reachable:
            roots.append(eid)
            _mark_reachable(eid)

    return {
        "by_id": by_id,
        "children": dict(children),
        "roots": list(dict.fromkeys(roots)),
        "ordered_ids": ordered_ids,
        "missing_parents": missing_parents,
        "cycles": cycles,
        "cycle_edges": cycle_edges,
    }


def render_experiment_tree(records: Sequence[Mapping[str, Any]]) -> str:
    """Render EXPERIMENT_TREE.md with both Unicode text tree and Mermaid flowchart."""
    updated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# 实验谱系树 (EXPERIMENT TREE)",
        "",
        f"> 自动生成于 `{updated}` · 共 `{len(records)}` 条实验记录。",
        "",
    ]

    if not records:
        lines += [
            "当前正式实验账本为空（`0` 条记录）。完成第一条 Baseline 实验后将自动生成文本树与 Mermaid 谱系图。",
            "",
        ]
        return "\n".join(lines)

    info = analyze_lineage(records)
    by_id = info["by_id"]
    children = info["children"]
    roots = info["roots"]
    missing_parents = info["missing_parents"]
    cycles = info["cycles"]
    cycle_edges = info["cycle_edges"]

    lines += [
        f"- 根节点数：`{len(roots)}`",
        f"- 缺失父实验引用：`{len(missing_parents)}`",
        f"- 检测到的循环引用：`{len(cycles)}`",
        "",
    ]

    if missing_parents or cycles:
        lines += ["## 谱系异常告警", ""]
        for mp in missing_parents:
            lines.append(
                f"- **缺失父实验**：`{mp['exp_id']}` 指向不存在的父实验 `{mp['missing_parent_id']}`。"
            )
        for cyc in cycles:
            lines.append(f"- **循环引用**：`{' -> '.join(cyc)}`。")
        lines.append("")

    # Unicode text tree
    lines += ["## 1. 文本谱系树", "", "```text"]
    missing_map = {m["exp_id"]: m["missing_parent_id"] for m in missing_parents}
    visited_global: set[str] = set()

    def _emit(node_id: str, prefix: str, is_last: bool, is_root: bool, stack: set[str]) -> None:
        rec = by_id[node_id]
        label = _format_node_summary(rec)
        if node_id in missing_map:
            label += f" [missing parent: {missing_map[node_id]}]"
        if node_id in stack:
            connector = "" if is_root else ("└── " if is_last else "├── ")
            lines.append(f"{prefix}{connector}{node_id} [cycle ref]")
            return
        if is_root:
            lines.append(label)
            child_prefix = ""
        else:
            connector = "└── " if is_last else "├── "
            lines.append(f"{prefix}{connector}{label}")
            child_prefix = prefix + ("    " if is_last else "│   ")

        visited_global.add(node_id)
        node_children = [c for c in children.get(node_id, []) if (node_id, c) not in cycle_edges]
        next_stack = stack | {node_id}
        for i, ch in enumerate(node_children):
            _emit(ch, child_prefix, i == len(node_children) - 1, False, next_stack)

    for idx, root_id in enumerate(roots):
        if idx > 0:
            lines.append("")
        _emit(root_id, "", True, True, set())
    lines += ["```", ""]

    # Mermaid flowchart
    lines += [
        "## 2. Mermaid 演化图",
        "",
        "```mermaid",
        "flowchart TD",
        "    classDef baseline fill:#dbeafe,stroke:#2563eb,color:#1e3a8a,stroke-width:2px;",
        "    classDef keep fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px;",
        "    classDef discard fill:#f3f4f6,stroke:#6b7280,color:#374151;",
        "    classDef failed fill:#fee2e2,stroke:#dc2626,color:#7f1d1d;",
    ]
    for eid in info["ordered_ids"]:
        rec = by_id[eid]
        summary = _sanitize_mermaid_label(_format_node_summary(rec))
        status = str(rec.get("status") or "completed")
        verdict = str(rec.get("verdict") or "")
        css_class = "failed" if status in {"failed", "interrupted", "invalid"} else (
            verdict if verdict in {"baseline", "keep", "discard"} else "discard"
        )
        lines.append(f'    {eid}["{summary}"]:::{css_class}')

    for eid in info["ordered_ids"]:
        rec = by_id[eid]
        pid = rec.get("parent_id")
        if pid and str(pid) in by_id:
            edge_note = " -.->|cycle| " if (str(pid), eid) in cycle_edges else " --> "
            lines.append(f"    {pid}{edge_note}{eid}")

    lines += ["```", ""]
    graphs = module_graphs(records)
    if graphs:
        lines += ["## 3. 单模块对照图", ""]
        for graph in graphs:
            lines += [render_graph(graph), ""]
    return "\n".join(lines)


def has_relationships(records: Sequence[Mapping[str, Any]]) -> bool:
    return any(r.get("parent_id") for r in records) or any(
        graph["edges"] for graph in module_graphs(records)
    )


def write_experiment_tree(
    registry: ExperimentRegistry | None = None,
    *,
    workspace_root: str | Path | None = None,
) -> Path:
    """Rebuild and atomically write EXPERIMENT_TREE.md inside workspace_root."""
    reg = registry or ExperimentRegistry(workspace_root=workspace_root)
    records = reg.load_records(apply_amendments=True, merge_sync_state=True)
    target = reg.layout.graph
    if reg.layout.compact and not target.exists() and not has_relationships(records):
        return target
    content = render_experiment_tree(records)
    return atomic_write_text(target, content)
