# AI Agent Research Experiment Manager (v0.2.0)

[中文文档 (README.md)](README.md) | [Architecture](docs/architecture.md) | [Quickstart](docs/quickstart.md) | [Protocol](docs/experiment_protocol.md) | [Agent Workflow](docs/agent_workflow.md)

A **lightweight, local-first MLflow experiment manager** with **zero `mlflow` dependency inside training environments**. Designed so any AI Agent can `git clone` it and immediately run disciplined, comparable, multi-model research inside a **fixed workspace directory contract**.

---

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

---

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
│   ├── doctor.py                  # One-shot environment, directory & registry audit
│   ├── start_mlflow.py            # Cross-platform MLflow launcher (+ thin .ps1 wrapper)
│   ├── run_model.py               # Multi-model / multi-venv launcher
│   ├── query_experiments.py       # Agent query CLI (human + JSON)
│   ├── sync_mlflow.py             # Idempotent offline backfill
│   ├── clean_checkpoints.py       # Protection audit & dry-run cleanup preview
│   └── rebuild_dashboard.py       # Rebuild leaderboard & lineage tree
├── examples/
│   ├── minimal_pytorch.py         # Minimal copy-paste PyTorch template
│   └── demo_full.py               # Full synthetic demo (temp dir default, zero repo pollution)
├── tests/                         # Automated test suite
└── docs/                          # Architecture, protocol, quickstart & agent workflow
```

---

## Quick Setup (Cross-Platform)

```bash
# 1. Clone and install minimal client dependency (does not touch PyTorch/CUDA)
git clone <your-repo-url>
cd <project-root>
pip install -e .

# 2. (Optional) Dedicated MLflow tracking server environment
conda create -n mlflow-server python=3.11 -y
conda activate mlflow-server
pip install "mlflow>=2.14" PyYAML

# 3. Copy local env mapping template and fill in Python paths (gitignored)
cp configs/env.local.yaml.example configs/env.local.yaml

# 4. Run workspace self-check (recommended first command for AI Agents)
python scripts/doctor.py --json
```

---

## Starting MLflow & Opening the UI

```bash
python scripts/start_mlflow.py
# Background mode:
python scripts/start_mlflow.py --background
# Custom port / storage directory:
python scripts/start_mlflow.py --port 5000 --storage-dir ./mlflow_storage
```

Open <http://127.0.0.1:5000> (binds localhost-only `127.0.0.1` by default). On Windows PowerShell, `.\scripts\start_mlflow.ps1` is a thin wrapper over `scripts/start_mlflow.py`.

---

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
4. Launch every run uniformly (`PYTHONPATH`, `EXP_MANAGER_ROOT`, `EXP_MODEL_ID`, `EXP_TRACKING_URI` are injected automatically):
   ```bash
   python scripts/run_model.py --list
   python scripts/run_model.py --model my_model --config configs/experiments/example_experiment.yaml -- --lr 5e-4
   ```

With `workspace.model_registry_mode: "strict"`, `ExperimentTracker` blocks unregistered model names automatically once `configs/models.yaml` is populated.

---

## Minimal Training Script Integration

See [examples/minimal_pytorch.py](examples/minimal_pytorch.py):

```python
from exp_logger import ExperimentTracker, compute_split_digest

split_digest = compute_split_digest(train_ids, val_ids, test_ids)

with ExperimentTracker(
    project="MyResearch",
    experiment="Model-Ablation",
    model_name="my_model",
    hypothesis="Lower learning rate reduces late-epoch oscillation",
    change="lr 1e-3 -> 5e-4",
    parent_id="exp_001",
    config={"lr": 5e-4, "epochs": 20, "batch_size": 32, "seed": 42},
    protocol={
        "dataset": "MyDataset",
        "dataset_version": "v1.0",
        "split_name": "split_v1",
        "split_digest": split_digest,
        "task_type": "classification",
        "protocol_id": "protocol_v1",
        "training_budget": "epochs=20",
        "sampling_strategy": "standard",
        "primary_metric": "val_f1",
        "higher_is_better": True,
    },
    retention={"is_ablation": False, "retention_reason": ""},
) as tracker:
    for epoch in range(20):
        tracker.log_metrics({"train_loss": train_loss, "val_loss": val_loss, "val_f1": val_f1}, step=epoch)
    tracker.finish(metrics={"val_loss": val_loss, "val_f1": val_f1}, checkpoint_path=ckpt_path)
```

---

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

python scripts/sync_mlflow.py --dry-run
python scripts/sync_mlflow.py

python scripts/clean_checkpoints.py
python scripts/clean_checkpoints.py --execute --confirm-delete

python scripts/rebuild_dashboard.py
python examples/demo_full.py
pytest -p no:cacheprovider tests -v
```

---

## Scope (v0.2.0)

No custom web frontend, Docker/Kubernetes, cloud storage, distributed scheduler, auto-HPO, LLM API calls, or vector databases — intentionally kept small, predictable, and easy to audit.
