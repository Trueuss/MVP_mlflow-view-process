# AI Agent Research Experiment Manager (v0.3.0)

[Release notes and upgrade guidance](CHANGELOG.md#english)

[中文文档 (README.md)](README.md) | [Architecture](docs/architecture.md) | [Quickstart](docs/quickstart.md) | [Protocol](docs/experiment_protocol.md) | [Agent Workflow](docs/agent_workflow.md)

A **lightweight, local-first MLflow experiment manager** with **zero `mlflow` dependency inside training environments**. Designed so any AI Agent can `git clone` it and immediately run disciplined, comparable, multi-model research inside a **fixed workspace directory contract**.

---

## Core architecture

Researchers and AI agents use past results to form a hypothesis. One tracking interface feeds local comparisons, dashboards and MLflow.

```mermaid
flowchart TD
    A["Researcher and AI agent"] --> P["Check evaluator · Reproduce baseline · Review and freeze"]
    P -->|Admission checks| B["Train and evaluate"]
    B -->|Parameters, step metrics and results| C["Tracking API<br/>ExperimentTracker"]
    C --> D[("Local experiment records<br/>Compare within groups and append to ledger")]
    D --> E["History, leaderboard, lineage and module graph"]
    E -->|Guide the next experiment| A
    D --> F["Checkpoint protection and cleanup preview"]
    C -. Live sync .-> G["MLflow<br/>Training curves and comparisons"]
    D -. Backfill after recovery .-> G
    style D fill:#d9f4e9,stroke:#16765b,color:#103e33,stroke-width:2px
```

**Solid arrows show the local workflow. Dashed arrows show optional sync.** Training and local logging continue while MLflow is offline. Run `python scripts/sync_mlflow.py` once the server is available again.

## Quick start

Use Git and Python 3.9+ with PyYAML. Launch from a Git checkout. Keep the template clean and work in the independent project.

```powershell
git clone --branch v0.3.0 https://github.com/Trueuss/MVP_mlflow-view-process.git
Set-Location MVP_mlflow-view-process
python -m pip install -r requirements.txt
python scripts/check_clean.py --json
python examples/demo_evaluation.py
python scripts/init_project.py --name MyResearch --path ..
Set-Location ../MyResearch
python scripts/doctor.py --json
```

The demo uses synthetic predictions in a disposable project. A healthy workspace may still report an uninitialized protocol. Register a model, validate the evaluator, reproduce the baseline and review the report before formal runs.

## Multi-Model & Multi-Virtualenv Workflow

1. Place each model in one fixed folder `models/<model_id>/` (never duplicate `models/<model_id>_v2/` for ablations).
2. Register models in `configs/models.yaml` (no local paths):
   ```yaml
   models:
     baseline_a:
       code_dir: "models/baseline_a"
       entrypoint: "models/baseline_a/train.py"
       env: "env_model_a"
       role: "baseline"
       modifiable: false
       description: "Reference baseline"
     my_model:
       code_dir: "models/my_model"
       entrypoint: "models/my_model/train.py"
       env: "env_model_b"
       role: "proposed"
       modifiable: true
       description: "Proposed architecture"
   ```
3. Map logical env names in your gitignored `configs/env.local.yaml`:
   ```yaml
   envs:
     mlflow_server: "/path/to/envs/mlflow-server/bin/python"
     env_model_a: "/path/to/envs/model_a/bin/python"
     env_model_b: "/path/to/envs/model_b/bin/python"
   ```
4. Check registration with `python scripts/run_model.py --list`. Install PyYAML in each training environment.

## Minimal Training Script Integration

See [the runnable fixture](examples/minimal_pytorch.py). Replace synthetic predictions with your own validation function.

```python
import os
from pathlib import Path
import yaml
from exp_logger import ExperimentTracker

cfg = yaml.safe_load(Path(os.environ["EXP_CONFIG_PATH"]).read_text(encoding="utf-8"))
with ExperimentTracker(
    project=cfg["project"], experiment=cfg["experiment"], protocol=cfg["protocol"],
    config=cfg["training"], resources=cfg["resources"], modules=cfg.get("modules"),
    parent_id=cfg.get("parent_id"), change=cfg["change"], hypothesis=cfg["hypothesis"],
) as tracker:
    for epoch in range(cfg["training"]["epochs"]):
        loss = train_epoch()
        y_val, pred_val = validate_model()
        tracker.log_metrics({"train_loss": loss}, step=epoch)
        tracker.log_predictions(y_val, pred_val, step=epoch)
    tracker.finish(checkpoint_path=ckpt_path)
```

## Approve evaluation before formal training

Run `python examples/demo_evaluation.py` for a disposable synthetic example. Register your model in a research workspace before the following steps.

```powershell
python scripts/evaluation.py init --id protocol_v1
# Edit configs/protocols/protocol_v1.yaml and the experiment config before validation.
python scripts/evaluation.py validate
# Repeat the candidate command with a separate config for every planned seed.
python scripts/run_model.py --candidate --model my_model --config configs/experiments/example_experiment.yaml
python scripts/evaluation.py status
# Review the report before supplying its approval_digest.
$approval = Read-Host "approval_digest"
python scripts/evaluation.py freeze --approve $approval
```

New projects enforce admission by default. Legacy workspaces opt in with init. Candidates stay outside the ledger until approval. Run one candidate per planned seed. Freeze requires the mean validation score to match the reference within absolute tolerance. Formal runs omit `--candidate`. Use `archive --reason "..."` to close a version or `invalidate --reason "..."` to exclude its results from local ranking. Initialize a fresh ID to change the protocol.

Use `ablation` for fixed training settings and explicit modules. Use `comparison` for multiple models, omitting modules and declaring allowed tuning values and a per-model, per-seed configuration budget. Resource limits apply to reported measurements. Evaluation uses your existing benchmark. Built-ins score accuracy, macro F1 (fixed labels), MAE and MSE. Trusted custom Python evaluators expose `evaluate(truth, predictions)`. Supply synthetic known answers for validation. The evaluator selects the best or last reported validation epoch. Use `log_predictions` with zero-based epochs and keep raw targets out of configs. See [protocol details in Chinese](docs/evaluation.md).


After freezing, create `add_a.yaml` from the baseline config and set `parent_id`, `modules: [A]`, the measured resource values, hypothesis and change. Preview before launching.

```powershell
python scripts/run_model.py --model my_model --config configs/experiments/add_a.yaml --dry-run --json
python scripts/run_model.py --model my_model --config configs/experiments/add_a.yaml
```

## Module comparison graph

Keep `parent_id` for training ancestry and pass the full set of active optional modules as `modules` to `ExperimentTracker` or `log_experiment`. Use `[]` for a plain baseline. With frozen evaluation, pass `resources={"parameter_count": 10000}` and follow the approved range. Legacy graph runs require a fixed `split_digest`. Keep other hyperparameters fixed and use separate `custom_group` values for different settings.

```mermaid
flowchart TD
    base["Baseline · 0.80"] -->|"+A  +0.05"| a["A · 0.85"]
    base -->|"+B  +0.03"| b["B · 0.83"]
    base -->|"+C  +0.01"| c["C · 0.81"]
    a -->|"+B  +0.03"| ab["A+B · 0.88"]
    b -->|"+A  +0.05"| ab
    a -->|"+C  +0.01"| ac["A+C · 0.86"]
    c -->|"+A  +0.05"| ac
    style ab fill:#dcfce7,stroke:#15803d,color:#14532d,stroke-width:3px
```

These synthetic validation F1 scores illustrate why a local gain can coexist with a global `discard`. A+C improves over A by 0.01 but falls short of A+B. Each edge adds one module within a comparable baseline round. Reverse the gain for removal. Positive gains always indicate improvement. The graph and evidence for untested neighbors appear in `EXPERIMENT_TREE.md`. Suggestions are hypotheses, not predictions.

```powershell
# Synthetic demo in a temporary workspace
python examples/demo_module_graph.py
# Query a recorded round using any experiment ID in that round
python scripts/query_experiments.py --graph exp_001 --json
```

## MLflow and offline recovery

Reuse a separate MLflow environment. If needed, create it once with `conda create -n mlflow-server python=3.11 -y` and `conda run -n mlflow-server python -m pip install "mlflow>=2.14"`. Point `envs.mlflow_server` at its Python if auto-discovery fails.

```powershell
python scripts/start_mlflow.py
```

Open the printed localhost URL. The template uses port 5000, new projects normally start at 5001. In another terminal preview pending runs with `python scripts/sync_mlflow.py --dry-run`, then run `python scripts/sync_mlflow.py`.

## Everyday Commands

```bash
python scripts/query_experiments.py --best --json
python scripts/query_experiments.py --recent 10
python scripts/query_experiments.py --id exp_002
python scripts/query_experiments.py --compare exp_001 exp_002
python scripts/query_experiments.py --verdict discard
python scripts/query_experiments.py --failed
python scripts/query_experiments.py --keyword attention
python scripts/query_experiments.py --lineage exp_002
python scripts/query_experiments.py --graph exp_001 --json
python scripts/query_experiments.py --pending-sync --json

python scripts/sync_mlflow.py --dry-run
python scripts/sync_mlflow.py

python scripts/clean_checkpoints.py


python scripts/rebuild_dashboard.py
python examples/demo_full.py
python -m pytest -p no:cacheprovider tests -v
```

## Keep the template clean

After installing dependencies, run these commands from the template root. Choose a parent directory outside the template.

```powershell
python scripts/check_clean.py --json
python scripts/init_project.py --name MVP-Test --path E:\code
Set-Location E:\code\MVP-Test
python scripts/doctor.py --json
```

The read-only template audit exits with 0 on success and 1 on findings. It checks Git changes, the ledger, model registry, experiment directories, local mappings, common weights and database files. It skips Python tool caches and does not scan file contents for secrets. Use `doctor.py` for research copies, which intentionally contain local mappings.

Initialization copies framework sources and selected template files from the Git working tree. It inherits tracking settings, sets the project name and local endpoint, creates empty dashboards, ledger and model registry, and generates a local environment mapping. The destination must be new. The independent Git repository starts on `main` without remotes or commits. Review files before committing. Clear any existing `EXP_MANAGER_ROOT` override or point it at the new project before training.

The first available port in 5001–5100 is checked but not reserved. Use distinct values such as `--port 5012` for projects whose servers may be offline during setup. Initialization does not start MLflow, install models or create Conda environments.

## Key Features

- **Fixed Folder Contract**: Top-level directories are whitelisted in `configs/tracking.yaml` and enforced by `scripts/doctor.py`, stopping AI Agents from spawning ad-hoc `test2/` or `model_new/` directories.
- **Multi-Model & Multi-Virtualenv Registry**: Register every model once in `configs/models.yaml` under `models/<model_id>/`; map machine-local virtual environment executables in gitignored `configs/env.local.yaml`; launch any model uniformly via `scripts/run_model.py`.
- **Single Pure-Stdlib MLflow REST v2.0 Client**: Training environments need **no `mlflow` package installed or upgraded**, protecting PyTorch/CUDA stacks. Outages degrade gracefully to `pending_sync` with idempotent backfill.
- **Append-Only Facts & Clean State Separation**: `experiments.jsonl` stores immutable run facts, `experiments_amendments.jsonl` stores research-level post-hoc notes only, and MLflow sync mappings live exclusively in `tracking/sync_state.json` (batch-written once per sync).
- **Automated Leaderboard, Lineage & Safe Checkpoint Auditing**: Auto-generates `LEADERBOARD.md` and `EXPERIMENT_TREE.md` (Unicode tree + Mermaid DAG). Checkpoint cleanup defaults strictly to `dry-run` with path/symlink/extension guards.

## Fixed Directory Structure

```text
<project-root>/
├── AGENTS.md                      # Primary AI Agent rules (pointed to by CLAUDE.md)
├── pyproject.toml                 # Editable install support (`pip install -e .`)
├── exp_logger.py                  # Unified tracking facade (rebuilds dashboards when run directly)
├── experiments.jsonl              # Append-only ledger (do not hand-edit)
├── LEADERBOARD.md                 # Auto-generated grouped leaderboard
├── EXPERIMENT_TREE.md             # Auto-generated lineage tree (text + Mermaid)
├── configs/
│   ├── evaluation.example.yaml    # Evaluation template
│   ├── protocols/                 # Created by init, holds versioned YAML and state.json
│   ├── tracking.yaml              # Directory whitelist, registry mode, MLflow & safety policies
│   ├── models.yaml                # Multi-model registry (tracked in Git, no local paths)
│   ├── env.local.yaml.example     # Machine-local virtualenv mapping template
│   └── experiments/               # Per-run / ablation YAML configs
├── data/                          # Datasets & frozen splits (`data/splits/`)
├── models/                        # Single source of truth for all model code (`models/<model_id>/`)
├── runs/                          # Isolated run outputs (`runs/YYYY-MM-DD/<run_uid>/`)
├── mlflow_storage/                # Local MLflow SQLite DB + Artifacts
├── experiment_manager/            # Core library (pure-stdlib REST v2.0 client)
├── scripts/
│   ├── init_project.py            # Create an independent project
│   ├── check_clean.py             # Read-only template audit
│   ├── evaluation.py              # Validate, freeze and retire protocols
│   ├── doctor.py                  # One-shot environment, directory & registry audit
│   ├── start_mlflow.py            # Cross-platform MLflow launcher (+ thin .ps1 wrapper)
│   ├── run_model.py               # Multi-model / multi-venv launcher
│   ├── query_experiments.py       # Agent query CLI (human + JSON)
│   ├── sync_mlflow.py             # Idempotent offline backfill
│   ├── clean_checkpoints.py       # Protection audit & dry-run cleanup preview
│   └── rebuild_dashboard.py       # Rebuild leaderboard & lineage tree
├── examples/
│   ├── demo_evaluation.py         # Disposable evaluation demo
│   ├── demo_module_graph.py       # Synthetic module contrasts
│   ├── minimal_pytorch.py         # Minimal copy-paste PyTorch template
│   └── demo_full.py               # Full synthetic demo (temp dir default, zero repo pollution)
├── tests/                         # Automated test suite
└── docs/                          # Architecture, protocol, quickstart & agent workflow
```

## Agent handoff and boundaries

Read [AGENTS.md](AGENTS.md) and [the evaluation guide](docs/evaluation.md). Check the workspace and protocol first. Review prior failures and module contrasts before proposing one change. Only the researcher approves real protocols. Keep protected checkpoints and preview cleanup. Run tests with pytest and psutil installed in a development environment. The live integration test also needs a discoverable MLflow server executable.

The package provides local CLI and Python workflows. Automated interaction analysis, publication tables and installable agent plugins are future work.
