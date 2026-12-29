"""Derive single-module comparisons from measured runs, independent of training ancestry."""
from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from statistics import median
from typing import Any, Mapping, Sequence

from .utils import is_finite_number


def module_fields(modules: Sequence[str] | None, split_digest: str | None,
                  parameter_count: int | None = None, parameter_range: Sequence[int] | None = None,
                  *, require_split: bool = True) -> dict:
    """None means legacy/unannotated. An explicit empty set means no optional modules."""
    if modules is None:
        if parameter_count is not None or parameter_range is not None:
            raise ValueError("Parameter budgets require explicit modules")
        return {}
    if not isinstance(modules, (tuple, list)) or any(
        not isinstance(m, str) or not re.fullmatch(r"[\w][\w.-]*", m) for m in modules
    ):
        raise ValueError("modules must be a list of module IDs (letters, digits, _, . or -)")
    if len(set(modules)) != len(modules):
        raise ValueError("Duplicate module ID")
    if require_split and (not isinstance(split_digest, str) or split_digest.strip().lower() in {"", "unspecified", "none"}):
        raise ValueError("Module comparisons require split_digest")
    fields: dict[str, Any] = {"modules": sorted(modules)}
    if parameter_count is not None or parameter_range is not None:
        if (not isinstance(parameter_range, (tuple, list)) or len(parameter_range) != 2
                or any(type(n) is not int for n in (*parameter_range, parameter_count))
                or not 0 < parameter_range[0] <= parameter_count <= parameter_range[1]):
            raise ValueError("Provide parameter_count within a positive integer parameter_range [min, max]")
        fields.update(parameter_count=parameter_count, parameter_range=list(parameter_range))
    return fields


def _suggest(best: dict, edges: list[dict], by_id: dict, attempted: set, threshold: float) -> list[dict]:
    """Transfer a one-step contrast from the closest available module contexts."""
    current = frozenset(best["modules"])
    evidence = defaultdict(list)
    for edge in edges:
        module = edge["module"]
        adding = module not in current
        source = edge["from_id"] if adding else edge["to_id"]
        target = edge["to_id"] if adding else edge["from_id"]
        distance = len(current.symmetric_difference(by_id[source]["modules"]))
        evidence[module].append((distance, source, target, edge["gain_add" if adding else "gain_remove"]))

    proposals = []
    for module, observations in evidence.items():
        candidate = current ^ {module}
        if candidate in attempted:
            continue
        nearest = min(row[0] for row in observations)
        support = [{"from_id": a, "to_id": b, "gain": g}
                   for d, a, b, g in observations if d == nearest]
        gain = median(Decimal(str(row["gain"])) for row in support)
        if gain > Decimal(str(threshold)):
            proposals.append({
                "parent_id": best["exp_id"], "operation": "remove" if module in current else "add",
                "module": module, "modules": sorted(candidate), "evidence": support,
                "median_observed_gain": float(gain), "context_distance": nearest,
            })
    return sorted(proposals, key=lambda p: (p["context_distance"], -p["median_observed_gain"], p["module"]))


def _build_round(rows: list[Mapping[str, Any]]) -> dict:
    base = rows[0]
    metric = base["primary_metric"]
    direction = 1 if base["higher_is_better"] else -1
    nodes, excluded = [], []
    index = defaultdict(list)
    for row in rows:
        score = row.get("metrics", {}).get(metric)
        if row["status"] != "completed" or not is_finite_number(score):
            excluded.append({"exp_id": row["exp_id"], "modules": row["modules"], "status": row["status"]})
            continue
        node = {k: row.get(k) for k in ("exp_id", "modules", "parent_id", "verdict", "parameter_count")}
        node["score"] = score
        nodes.append(node)
        index[frozenset(row["modules"])].append(node)

    # Index after collecting every run: a subtraction or a late control can close a diamond.
    edges = []
    for larger in nodes:
        active = frozenset(larger["modules"])
        for module in larger["modules"]:
            for smaller in index.get(active - {module}, ()):
                delta = float(Decimal(str(larger["score"])) - Decimal(str(smaller["score"])))
                edges.append({"from_id": smaller["exp_id"], "to_id": larger["exp_id"],
                              "module": module, "delta": delta, "gain_add": direction * delta,
                              "gain_remove": -direction * delta})

    best = max(nodes, key=lambda n: direction * n["score"])
    by_id = {n["exp_id"]: n for n in nodes}
    attempted = {frozenset(r["modules"]) for r in rows}
    return {
        "baseline_id": base["exp_id"], "best_id": best["exp_id"], "group_label": base["group_label"],
        "comparability": base["comparability"], "min_delta": base.get("min_delta", 0.0),
        "primary_metric": metric, "higher_is_better": base["higher_is_better"],
        "parameter_range": base.get("parameter_range"), "nodes": nodes, "edges": edges,
        "excluded": excluded,
        "recommendations": _suggest(best, edges, by_id, attempted, base.get("min_delta", 0.0)),
    }


def module_graphs(records: Sequence[Mapping[str, Any]], exp_id: str | None = None) -> list[dict]:
    """Partition ledger order by exact protocol and baseline resets, including failed attempts."""
    rounds = []
    active = {}
    for row in records:
        if row.get("modules") is None:
            continue
        key = row["group_key"]
        if row.get("verdict") == "baseline":
            # An invalidated baseline is still a boundary, never merge its runs with an older round.
            active.pop(key, None)
            if row["status"] != "completed" or not is_finite_number(row["metrics"].get(row["primary_metric"])):
                continue
            active[key] = []
            rounds.append(active[key])
        if key in active:
            active[key].append(row)
    return [_build_round(rows) for rows in rounds
            if exp_id is None or any(r["exp_id"] == exp_id for r in rows)]


def render_graph(graph: dict) -> str:
    """Markdown shared by the lineage dashboard and the human CLI."""
    lines = [f"### {graph['baseline_id']} · {graph['group_label']}", "",
             f"最优 **{graph['best_id']}**。"
             "箭头表示增加一个模块，反向移除时增益取反。正值表示改善，与训练顺序无关。",
             "", "```mermaid", "flowchart TD"]
    for n in graph["nodes"]:
        eid = n["exp_id"]
        label = " + ".join(n["modules"]) or "∅"
        mark = "Baseline" if eid == graph["baseline_id"] else n["verdict"]
        lines.append(f'    {eid}["{eid} · {label} · {n["score"]:.8g} · {mark}"]')
    for e in graph["edges"]:
        lines.append(f'    {e["from_id"]} -->|"+{e["module"]}  {e["gain_add"]:+.6g}"| {e["to_id"]}')
    lines += [f'    style {graph["best_id"]} fill:#dcfce7,stroke:#15803d,color:#14532d,stroke-width:3px',
              "```", "", "**待验证的单模块改动**（依据相近组合的观察值，不是预测分数）", ""]
    for rec in graph["recommendations"]:
        op = "+" if rec["operation"] == "add" else "−"
        refs = "、".join(f'{r["from_id"]} → {r["to_id"]}' for r in rec["evidence"])
        lines.append(f'- 从 {rec["parent_id"]} {op}{rec["module"]}，参考 {refs}，'
                     f'历史增益中位数 {rec["median_observed_gain"]:+.6g}。')
    if not graph["recommendations"]:
        lines.append("暂无有正向证据且未尝试的相邻组合。")
    if graph["excluded"]:
        lines += ["", "未参与判优：" + "、".join(f'{n["exp_id"]} ({n["status"]})' for n in graph["excluded"])]
    return "\n".join(lines)
