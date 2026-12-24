"""Minimal copy-pasteable PyTorch training integration example.

Adapt this file inside `models/<your_model_id>/train.py`, register it in
`configs/models.yaml`, and launch via:
    python scripts/run_model.py --model <your_model_id> --config configs/experiments/<cfg>.yaml
"""

from __future__ import annotations

import math
from exp_logger import ExperimentTracker, compute_split_digest


def main() -> None:
    # Replace with real dataset split IDs (full digest — never truncated).
    train_ids = list(range(0, 80))
    val_ids = list(range(80, 100))
    test_ids = list(range(100, 120))
    split_digest = compute_split_digest(train_ids, val_ids, test_ids)

    config = {"lr": 1e-3, "batch_size": 32, "epochs": 5, "seed": 42}

    with ExperimentTracker(
        project="MyResearch",
        experiment="Baseline",
        model_name="my_model",
        hypothesis="Establish reproducible initial baseline on validation split.",
        change="Initial baseline configuration",
        parent_id=None,
        is_baseline=True,
        config=config,
        protocol={
            "dataset": "MyDataset",
            "dataset_version": "v1.0",
            "split_name": "default_split",
            "split_digest": split_digest,
            "task_type": "classification",
            "protocol_id": "protocol_v1",
            "training_budget": f"epochs={config['epochs']}",
            "sampling_strategy": "standard",
            "primary_metric": "val_f1",
            "higher_is_better": True,
        },
        retention={
            "is_ablation": False,
            "is_formal_paper": False,
            "retain_checkpoint": False,
            "retention_reason": "",
        },
    ) as tracker:
        for epoch in range(config["epochs"]):
            # Insert your real PyTorch train/eval loop here.
            train_loss = 1.0 * math.exp(-0.35 * epoch)
            val_loss = train_loss + 0.08
            val_f1 = min(0.95, 0.65 + 0.06 * epoch)
            tracker.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1},
                step=epoch,
            )

        tracker.finish(
            metrics={"val_loss": val_loss, "val_f1": val_f1},
            notes="Minimal integration template completed.",
        )


if __name__ == "__main__":
    main()
