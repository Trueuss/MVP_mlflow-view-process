"""Evaluation contract v1. Changes require reviewing the compatibility fixtures."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal

from .utils import is_finite_number
from .workspace import resolve_model_spec


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def check_spec(p):
    try:
        t, e, s, b = (p[k] for k in ("training", "evaluation", "statistics", "baseline"))
        require(p["mode"] in ("ablation", "comparison"), "Invalid mode")
        fixed, tune = t["fixed"], t["tunable"]
        require(isinstance(fixed, dict) and isinstance(tune, dict) and not fixed.keys() & tune.keys()
                and "seed" not in fixed and "seed" not in tune, "Invalid training controls")
        require(type(fixed["epochs"]) is int and fixed["epochs"] > 0, "Fix positive epochs")
        require(type(t["max_trials"]) is int and t["max_trials"] > 0, "Invalid max_trials")
        require(all(isinstance(v, list) and v for v in tune.values()), "Declare allowed tuning values")
        require(p["mode"] == "comparison" or not tune, "Ablation cannot change training parameters")
        require(e["selection"] in ("best", "last") and e["primary_metric"].startswith("val_"),
                "Only validation metrics can select a model")
        require(type(e["higher_is_better"]) is bool and (
            e["metric"] == "custom" or e["higher_is_better"] == (e["metric"] in ("accuracy", "macro_f1"))),
            "Metric direction mismatch")
        require(isinstance(s["seeds"], list) and all(type(i) is int for i in s["seeds"])
                and len(set(s["seeds"])) == len(s["seeds"]) and type(s["min_runs"]) is int
                and 1 <= s["min_runs"] <= len(s["seeds"]), "Invalid seed plan")
        require(is_finite_number(s["min_delta"]) and s["min_delta"] >= 0, "Invalid min_delta")
        require(isinstance(b["model"], str) and b["model"] and is_finite_number(b["reference"])
                and is_finite_number(b["tolerance"]) and b["tolerance"] >= 0, "Invalid baseline")
        require(isinstance(b["modules"], list) and all(isinstance(m, str) and re.fullmatch(r"[\w][\w.-]*", m)
                for m in b["modules"])
                and len(set(b["modules"])) == len(b["modules"]), "Invalid baseline modules")
        require(not b["modules"] or p["mode"] == "ablation", "Only ablation permits baseline modules")
        require("parameter_count" in p["resources"], "Missing parameter_count range")
        for key, bounds in p["resources"].items():
            lo, hi = bounds
            require(is_finite_number(lo) and is_finite_number(hi) and 0 <= lo <= hi, f"Invalid range: {key}")
            if key == "parameter_count":
                require(type(lo) is int and type(hi) is int and lo > 0, "Invalid parameter_count range")
        require(isinstance(p.get("locked_files", []), list), "locked_files must be a list")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid evaluation protocol: {exc}") from exc


def controls(p, model, params, seed, modules, resources, candidate):
    t = p["training"]
    require(type(seed) is int and seed in p["statistics"]["seeds"], "Seed not in protocol")
    params = dict(params)
    require(params.pop("seed", seed) == seed, "Conflicting training seed")
    require(set(params) == set(t["fixed"]) | set(t["tunable"]), "Training keys differ from frozen protocol")
    for key, value in t["fixed"].items():
        require(digest(params[key]) == digest(value), f"Fixed training parameter changed: {key}")
    for key, values in t["tunable"].items():
        require(any(digest(params[key]) == digest(v) for v in values), f"Unapproved tuning value: {key}")
    if candidate or p["mode"] == "ablation":
        require(model == p["baseline"]["model"], "Unexpected backbone")
    if p["mode"] == "ablation":
        require(isinstance(modules, (list, tuple)), "Declare the complete modules list")
        if candidate:
            require(sorted(modules) == sorted(p["baseline"]["modules"]), "Unexpected baseline modules")
    else:
        require(modules is None, "Comparison mode groups models, omit modules")
    require(isinstance(resources, dict) and set(resources) == set(p["resources"]),
            "Declare exactly the protocol resource measurements")
    for key, (lo, hi) in p["resources"].items():
        value = resources.get(key)
        require(is_finite_number(value) and lo <= value <= hi, f"Resource outside approved range: {key}")
    require(type(resources["parameter_count"]) is int, "parameter_count must be an integer")
    return digest(params)


def check_budget(protocol, records, model, seed, trial):
    trials = {r.get("trial_digest") for r in records if r.get("protocol_digest") == protocol.fingerprint
              and r["model"] == model and r["seed"] == seed}
    require(len(trials | {trial}) <= protocol.spec["training"]["max_trials"], "Tuning budget exhausted")


def check_run(protocol, records, model, params, seed, modules, resources, candidate):
    resolve_model_spec(model, workspace_root=protocol.root)
    trial = controls(protocol.spec, model, params, seed, modules, resources, candidate)
    if candidate:
        require(str(seed) not in protocol.entry["candidates"], "Baseline seed already recorded")
    else:
        check_budget(protocol, records, model, seed, trial)
        expected = {r["run_uid"] for r in protocol.entry["candidates"].values()}
        approved = {r["run_uid"] for r in records if r["status"] == "completed"
                    and r.get("verified_baseline") and r.get("protocol_digest") == protocol.fingerprint}
        require(expected <= approved, "Missing verified baseline; check approval or retry freeze")
    return trial


def context(payload):
    return digest({k: payload.get(k) for k in (
        "project_id", "dataset", "dataset_version", "split_name", "split_digest",
        "task_type", "sampling_strategy", "training_budget", "custom_group")})


def select_step(value, best, higher, selection):
    return selection == "last" or best is None or (value > best if higher else value < best)


def improves(score, best, higher, min_delta):
    delta = Decimal(str(score)) - Decimal(str(best))
    return (delta if higher else -delta) > Decimal(str(min_delta))
