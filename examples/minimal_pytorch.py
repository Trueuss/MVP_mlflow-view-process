"""Registered training entrypoint example. Synthetic predictions only, no GPU required.

Copy this file into a disposable project's models/my_model/train.py.
Replace the synthetic loop with your own model before real research.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from exp_logger import ExperimentTracker


def main():
    cfg = yaml.safe_load(Path(os.environ["EXP_CONFIG_PATH"]).read_text(encoding="utf-8"))
    training = cfg["training"]
    modules = cfg.get("modules")
    with ExperimentTracker(
        project=cfg["project"], experiment=cfg["experiment"], protocol=cfg["protocol"],
        config=training, resources=cfg["resources"], modules=modules,
        hypothesis=cfg.get("hypothesis", "Synthetic integration check"),
        change=cfg.get("change", "Synthetic validation only"), parent_id=cfg.get("parent_id"),
        retention=cfg.get("retention"), enable_mlflow=False,
    ) as tracker:
        for epoch in range(training["epochs"]):
            # Train, then use model.eval() and collect validation labels and argmax class IDs.
            truth = [0, 1, 1, 0]
            predictions = [0, 0, 0, 0] if epoch == 0 else [0, 1, 1 if modules else 0, 0]
            tracker.log_predictions(truth, predictions, step=epoch)


if __name__ == "__main__":
    main()
