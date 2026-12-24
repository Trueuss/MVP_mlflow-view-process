# `models/` — Single Source of Truth for All Model Code

Every baseline, competitor, and proposed model in this workspace MUST live in its own registered directory under `models/<model_id>/` and be declared in `configs/models.yaml`.

## Hard Rules

1. **One model = one fixed directory** (`models/<model_id>/`).
2. **Never create shadow copies** such as `models/my_model_v2/`, `models/exp2/`, or root-level scratch folders when tuning hyperparameters or testing ablations. Modify `models/<model_id>/` in-place, switch behavior via `configs/experiments/*.yaml` or CLI flags, and let Git track code history.
3. **Protect reference baselines**: models marked `modifiable: false` in `configs/models.yaml` must not be modified by AI Agents.
4. **Launch uniformly** via `python scripts/run_model.py --model <model_id> --config configs/experiments/<cfg>.yaml`. Each model can target a separate Python/Conda virtual environment mapped in `configs/env.local.yaml` without installing `mlflow` inside that environment.
5. Run `python scripts/doctor.py --json` to verify no unregistered ghost directories exist under `models/`.
