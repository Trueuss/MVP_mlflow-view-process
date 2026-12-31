"""Unified multi-model / multi-virtualenv experiment launcher.

Reads `configs/models.yaml` and `configs/env.local.yaml`, validates that the model
lives in its registered `models/<model_id>/` directory, resolves its Python executable,
injects `PYTHONPATH` and `EXP_*` context variables, and executes the entrypoint.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiment_manager.utils import configure_utf8_console, load_tracking_config, resolve_workspace_root
from experiment_manager.workspace import load_models_registry, resolve_model_spec
from experiment_manager.evaluation_protocol import Protocol, check_run, digest, read_yaml, require, required
from experiment_manager.registry import ExperimentRegistry, resolve_parent


def main(argv: list[str] | None = None) -> int:
    configure_utf8_console()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    extra_args: list[str] = []
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        extra_args = raw_argv[sep + 1 :]
        raw_argv = raw_argv[:sep]

    parser = argparse.ArgumentParser(
        description="Launch a registered model in its dedicated virtual environment."
    )
    parser.add_argument("--workspace", default=None, help="Workspace root directory.")
    parser.add_argument("--model", default=None, help="Registered model_id from configs/models.yaml.")
    parser.add_argument("--list", action="store_true", help="List registered models and exit.")
    parser.add_argument("--candidate", action="store_true", help="Validate the baseline without formal registration")
    parser.add_argument("--config", default=None, help="Optional experiment YAML path passed via --config / EXP_CONFIG_PATH.")
    parser.add_argument("--tracking-uri", default=None, help="Optional MLflow Tracking URI override.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command and env without running.")
    parser.add_argument("--json", action="store_true", help="Output structured JSON for --list or --dry-run.")
    args = parser.parse_args(raw_argv)

    ws = resolve_workspace_root(args.workspace)
    cfg = load_tracking_config(ws)
    compact = cfg["workspace"].get("layout") == "compact"

    if args.list:
        models = load_models_registry(ws)
        if args.json:
            print(json.dumps(models, ensure_ascii=False, indent=2))
        elif not models:
            print("No models registered in configs/models.yaml yet.")
        else:
            for mid, spec in sorted(models.items()):
                print(
                    f"  {mid} | role={spec.get('role', 'proposed')} | "
                    f"env={spec.get('env', 'default')} | modifiable={spec.get('modifiable', True)} | "
                    f"entry={spec.get('entrypoint', '')}"
                )
        return 0

    if not args.model:
        parser.error("--model is required (or pass --list to inspect registered models).")

    records = ExperimentRegistry(ws).load_records()
    spec = resolve_model_spec(args.model, workspace_root=ws, config=cfg)

    cmd = [spec["python_exe"]]
    # External projects can carry an older exp_logger.py. Use the launching
    # engine for both admission and recording without installing it in training.
    if compact or Path(__file__).resolve().parents[2] != ws:
        cmd.append(str(Path(__file__).with_name("training_entry.py")))
    cmd.append(str(spec["entrypoint"]))
    if args.config:
        cfg_path = Path(args.config)
        resolved_cfg = (cfg_path if cfg_path.is_absolute() else (ws / cfg_path)).resolve()
        if compact and not resolved_cfg.is_relative_to(ws / "configs/experiments"):
            parser.error("Use a configuration inside configs/experiments/")
        cmd.extend(["--config", str(resolved_cfg)])
    else:
        resolved_cfg = None
    cmd.extend(extra_args)

    env = dict(os.environ)
    env["EXP_CANDIDATE"] = "1" if args.candidate else "0"
    if required(ws) or args.candidate:
        try:
            live = Protocol(ws).admit(args.candidate)
            require(resolved_cfg is not None and not extra_args, "Use --config without CLI training overrides")
            run = read_yaml(resolved_cfg)
            resolve_parent(records, run.get("parent_id"), candidate=args.candidate)
            require(run.get("model_id", args.model) == args.model, "Model ID mismatch")
            params = run["training"]
            metrics = live.spec["evaluation"]
            for k, v in {"protocol_id": live.id, "primary_metric": metrics["primary_metric"],
                         "training_budget": f"epochs={live.spec['training']['fixed']['epochs']}",
                         "higher_is_better": metrics["higher_is_better"]}.items():
                require(run.get("protocol", {}).get(k, v) == v, f"Protocol mismatch: {k}")
            check_run(live, records, args.model, params, params["seed"],
                      run.get("modules"), run["resources"], args.candidate)
            env["EXP_PROTOCOL_DIGEST"] = live.fingerprint
            env["EXP_PLAN_DIGEST"] = digest([params, run.get("modules"), run["resources"]])
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
            parser.error(f"Evaluation blocked: {exc}")
    elif resolved_cfg and resolved_cfg.suffix.lower() in (".yaml", ".yml"):
        # Legacy launchers also accept arbitrary non-YAML arguments.
        try:
            resolve_parent(records, read_yaml(resolved_cfg).get("parent_id"))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ws}{os.pathsep}{existing_pp}" if existing_pp else str(ws)
    env["EXP_MANAGER_ROOT"] = str(ws)
    env["EXP_MODEL_ID"] = spec["model_id"]
    env["EXP_MODEL_ROLE"] = spec["role"]
    env["EXP_MODEL_MODIFIABLE"] = str(spec["modifiable"]).lower()
    tracking_uri = args.tracking_uri or str(cfg.get("mlflow", {}).get("tracking_uri") or "http://127.0.0.1:5000")
    env["EXP_TRACKING_URI"] = tracking_uri
    if resolved_cfg is not None:
        env["EXP_CONFIG_PATH"] = str(resolved_cfg)

    if args.dry_run:
        info = {
            "model_id": spec["model_id"],
            "role": spec["role"],
            "modifiable": spec["modifiable"],
            "env": spec["env"],
            "python_exe": spec["python_exe"],
            "code_dir": spec["code_dir_rel"],
            "entrypoint": spec["entrypoint_rel"],
            "command": cmd,
            "cwd": str(ws),
            "tracking_uri": tracking_uri,
        }
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print(f"[DRY-RUN] model={info['model_id']} (role={info['role']}, env={info['env']})")
            print(f"  cwd     : {info['cwd']}")
            print(f"  command : {' '.join(cmd)}")
        return 0

    return subprocess.call(cmd, cwd=str(ws), env=env)
