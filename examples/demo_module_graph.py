"""Two rounds of synthetic module contrasts. Never writes to the template ledger."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exp_logger import log_experiment
from experiment_manager.module_graph import render_graph
from experiment_manager.query import ExperimentQuery
from experiment_manager.utils import compute_split_digest, configure_utf8_console


def demo(workspace: Path) -> list[dict]:
    query = ExperimentQuery(workspace)
    stages = []
    for modules, score, count, parent in [
        ([], 0.80, 10000, None),
        (["A"], 0.85, 10100, "exp_001"),
        (["B"], 0.83, 10150, "exp_001"),
        (["C"], 0.81, 10200, "exp_001"),
        (["A", "B"], 0.88, 10250, "exp_002"),
        (["A", "C"], 0.86, 10300, "exp_002"),
    ]:
        log_experiment(
            workspace_root=workspace, project="Demo", experiment="SyntheticModuleGraph",
            dataset="synthetic", model_name="ToyNet", seed=42, training_budget="epochs=10",
            split_digest=compute_split_digest(range(80), range(80, 90), range(90, 100)),
            parameter_count=count, parameter_range=(10000, 10500), modules=modules,
            parent_id=parent, change="+".join(modules) or "Baseline",
            hypothesis="Synthetic scores for graph verification only",
            metrics={"val_f1": score}, primary_metric="val_f1", enable_mlflow=False, quiet=True,
        )
        if "C" in modules:
            stages.append(query.graph("exp_001"))
    return stages


if __name__ == "__main__":
    configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        stages = demo(Path(folder))
    if args.json:
        print(json.dumps(stages, ensure_ascii=False, indent=2))
    else:
        print("# 模块对照演示（合成分数，无真实训练）")
        for step, graph in enumerate(stages, 1):
            print(f"\n## 第 {step} 轮\n\n{render_graph(graph)}")
