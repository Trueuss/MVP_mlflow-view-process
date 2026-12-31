# AI Agent Research Experiment Manager (v0.5.0)

[Release notes and upgrade guidance](CHANGELOG.md#english)

[中文文档 (README.md)](README.md) | [Architecture](docs/architecture.md) | [Quickstart](docs/quickstart.md) | [Protocol](docs/experiment_protocol.md) | [Agent Workflow](docs/agent_workflow.md)

## Let your agent create a research project

Open an agent with terminal access in the directory where you want to store your project. Paste the entire prompt below. No manual download or extraction is needed.

```text
Create a compact research project named MyResearch under the current directory. If that path already exists, stop and tell me. Do not overwrite it.

1. Save the absolute path of the current directory. Clone tag v0.5.0 from https://github.com/Trueuss/MVP_mlflow-view-process.git into a temporary directory.
2. In the temporary checkout, follow the README to prepare an isolated build environment. Run scripts/init_project.py with --name MyResearch and pass the absolute path from step 1 to --path. Omit --full and --zip.
3. Enter the new MyResearch directory, read its AGENTS.md and follow it to install dependencies in an isolated management environment. Check compatibility, the environment and evaluation status. Leave my training environment unchanged.
4. Report the project path and check results. Once we confirm the model, dataset and evaluation settings, help me register the model and reproduce the candidate baseline. Submit the evaluation report and wait for my approval before freezing the protocol or starting formal experiments.
```

This repository maintains the engine and template generator together. A fresh research project contains four root files and four working directories, plus Git metadata when initialized locally.

**Existing projects** can be checked from a separate management environment running v0.5.0. Replace the sample path with your project directory. These commands inspect local files without installing packages, migrating state or editing project rules. On failure, stop writes except for the researcher-confirmed freeze recovery described below. Keep the old environment and project files intact.

```powershell
research --version
research --workspace "E:\code\MyResearch" version --json
research --workspace "E:\code\MyResearch" update --check --json
research --workspace "E:\code\MyResearch" update --dry-run
research --workspace "E:\code\MyResearch" agent-guide
```

The check covers the local layout, ledger format and active evaluation evidence. It does not query a remote release service or verify all artifacts. Use `research doctor` and `research eval status` before training.

## Quick start

With a portable template ZIP, extract it and open the inner project folder. Skip the build step. GitHub's source archive includes developer tools. To generate a project from a source checkout, use Git, Python 3.9+ and a dedicated build environment.

```powershell
python -m pip install PyYAML "setuptools>=64" wheel
python scripts/init_project.py --name MyResearch --path ..
Set-Location ../MyResearch
```

In the new workspace, install the bundled engine into a separate management environment. Skip the first two lines if one is already active.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
research version --json
research update --check --json
research agent-guide
research doctor --json
research eval status
```

On Linux or macOS activate with `source .venv/bin/activate`. If scripts are disabled on Windows, call the executables inside `.venv/Scripts/` directly. The pinned engine wheel ships in `configs/`. PyYAML is required in management and training environments. Use a local package source for offline installs. A healthy workspace still needs baseline approval.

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

**Solid arrows show the local workflow. Dashed arrows show optional sync.** Training and local logging continue while MLflow is offline. Run `research sync` once the server is available again.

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
4. Check registration with `research run --list`. Install PyYAML in each training environment.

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
    retention=cfg.get("retention"),
    parent_id=cfg.get("parent_id"), change=cfg["change"], hypothesis=cfg["hypothesis"],
) as tracker:
    for epoch in range(cfg["training"]["epochs"]):
        loss = train_epoch()
        y_val, pred_val = validate_model()
        tracker.log_metrics({"train_loss": loss}, step=epoch)
        tracker.log_predictions(y_val, pred_val, step=epoch)
    tracker.finish(checkpoint_path=ckpt_path)
```

Set `retention.is_ablation` or `retention.is_formal_paper` to true for formal ablations or paper runs. Save the checkpoint in your training code and pass its path to `finish`. Declaring modules alone does not protect weights.

## Approve evaluation before formal training

In the source checkout, run `python examples/demo_evaluation.py` for a disposable synthetic example. Register your model in a research workspace before the following steps.

```powershell
research eval init --id protocol_v1
# Edit configs/protocols/protocol_v1.yaml and the experiment config before validation.
research eval validate
# Repeat the candidate command with a separate config for every planned seed.
research run --candidate --model my_model --config configs/experiments/example_experiment.yaml
research eval status
# Review the report before supplying its approval_digest.
$approval = Read-Host "approval_digest"
research eval freeze --approve $approval
```

If the check reports `recovery: retry_freeze`, pause training and review `research eval status`. Only after the researcher confirms the original approval digest, retry the same freeze command and repeat `research update --check`. For other failures, stop writes and inspect the original files.

New projects enforce admission by default. Legacy workspaces opt in with init. Candidates stay outside the ledger until approval. Run one candidate per planned seed. Freeze requires the mean validation score to match the reference within absolute tolerance. Formal runs omit `--candidate`. Use `archive --reason "..."` to close a version or `invalidate --reason "..."` to exclude its results from local ranking. Initialize a fresh ID to change the protocol.

Use `ablation` for fixed training settings and explicit modules. Use `comparison` for multiple models, omitting modules and declaring allowed tuning values and a per-model, per-seed configuration budget. Resource limits apply to reported measurements. Evaluation uses your existing benchmark. Built-ins score accuracy, macro F1 (fixed labels), MAE and MSE. Trusted custom Python evaluators expose `evaluate(truth, predictions)`. Supply synthetic known answers for validation. The evaluator selects the best or last reported validation epoch. Use `log_predictions` with zero-based epochs and keep raw targets out of configs. See [protocol details in Chinese](docs/evaluation.md).

After freezing, create `add_a.yaml` from the baseline config and set `parent_id`, `modules: [A]`, the measured resource values, hypothesis and change. Preview before launching.

```powershell
research run --model my_model --config configs/experiments/add_a.yaml --dry-run --json
research run --model my_model --config configs/experiments/add_a.yaml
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

These synthetic validation F1 scores illustrate why a local gain can coexist with a global `discard`. A+C improves over A by 0.01 but falls short of A+B. Each edge adds one module within a comparable baseline round. Reverse the gain for removal. Positive gains always indicate improvement. The graph and evidence for untested neighbors appear in `EXPERIMENT_GRAPH.md`. Suggestions are hypotheses, not predictions.

```powershell
# Query a recorded round using any experiment ID in that round
research graph exp_001 --json
```

## MLflow and offline recovery

Reuse a separate MLflow environment. If needed, create it once with `conda create -n mlflow-server python=3.11 -y` and `conda run -n mlflow-server python -m pip install "mlflow>=2.14"`. Point `envs.mlflow_server` at its Python if auto-discovery fails.

```powershell
research ui
```

Open the printed localhost URL. The template uses port 5000, new projects normally start at 5001. In another terminal preview pending runs with `research sync --dry-run`, then run `research sync`.

## Everyday Commands

```bash
research best --json
research query --recent 10
research query --id exp_002
research query --compare exp_001 exp_002
research query --verdict discard
research query --failed
research query --keyword attention
research query --lineage exp_002
research graph exp_001 --json
research query --pending-sync --json

research sync --dry-run
research sync

research clean

research rebuild
```

## Development and distribution

In the source checkout, add `--zip` to export a portable workspace without Git metadata, or `--full` for a legacy developer copy with scripts, tests and docs. The default creates an independent Git main branch with no remote or commits. The target must be new. Initialization chooses a free port in 5001–5100 without reserving it. Set distinct ports for concurrent projects.

```powershell
python scripts/check_clean.py --json
python scripts/init_project.py --name MyResearch --path .. --zip
python examples/demo_evaluation.py
python examples/demo_module_graph.py
python examples/demo_full.py --offline-only
python -m pytest -p no:cacheprovider tests -q
```

A fresh project contains `AGENTS.md`, `README.md`, `requirements.txt`, `.gitignore`, `configs/`, `models/`, `data/` and `runs/`. Create `configs/env.local.yaml` from the example only when needed. The ledger, amendments, sync state and local MLflow storage live under `.research/`. The first approved record creates the leaderboard. The first relationship creates the graph. Legacy workspaces keep their original paths. Back up local state, runs and protocol files separately from Git.

Run `research doctor` in a project or its subdirectories. Select an explicit project with `research --workspace PATH doctor` when working elsewhere.

## Source repository structure (full mode)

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
