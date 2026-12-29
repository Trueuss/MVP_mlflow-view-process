"""Local evaluation approval, immutable version identity and experiment admission."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from decimal import Decimal
from pathlib import Path

from . import evaluator
from .utils import atomic_write_json, is_finite_number, now_iso, workspace_lock
from .workspace import resolve_model_spec


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode()).hexdigest()


def read_yaml(path):
    import yaml
    try:
        obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {path}") from exc
    require(isinstance(obj, dict), f"Expected a mapping: {path}")
    return obj


def required(root):
    # Never inherit the template's admission flag in isolated legacy workspaces.
    path = root / "configs/tracking.yaml"
    return (root / "configs/protocols").exists() or (
        path.is_file() and read_yaml(path).get("evaluation_required", False))


def checked_file(root, relative):
    path = root / relative
    require(not Path(relative).is_absolute() and path.resolve() == path and path.is_file(),
            f"Expected a regular workspace file: {relative}")
    return path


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


class Protocol:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.folder = self.root / "configs/protocols"
        self.path = self.folder / "state.json"
        require(self.folder.resolve() == self.folder and not self.path.is_symlink(), "Linked protocol state")
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"versions": {}}
        self.id = self.state.get("active")
        self.entry = self.state["versions"].get(self.id, {})

    def initialize(self, name):
        require(isinstance(name, str) and re.fullmatch(r"[\w-]+", name), "Invalid protocol ID")
        require(name not in self.state["versions"], "Choose a new protocol ID")
        require(self.entry.get("status") in (None, "archived", "invalidated"),
                "Archive or invalidate the active protocol first")
        template = checked_file(self.root, "configs/evaluation.example.yaml").read_text(encoding="utf-8")
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / f"{name}.yaml").open("x", encoding="utf-8") as f:
            f.write(re.sub(r"(?m)^protocol_id: .*?$", f"protocol_id: {name}", template))
        self.state["active"] = name
        self.state["versions"][name] = {"status": "draft"}
        atomic_write_json(self.path, self.state)
        return {"protocol_id": name, "status": "draft"}

    def load(self, *, validating=False):
        require(self.id and re.fullmatch(r"[\w-]+", self.id), "Run scripts/evaluation.py init first")
        self.spec = p = read_yaml(checked_file(self.root, f"configs/protocols/{self.id}.yaml"))
        require(p.get("protocol_id") == self.id, "Protocol ID mismatch")
        check_spec(p)
        e = p["evaluation"]
        files = list(p.get("locked_files", []))
        if e["metric"] == "custom":
            files.append(e["file"])
        self.hashes = {name: hashlib.sha256(checked_file(self.root, name).read_bytes()).hexdigest()
                       for name in files}
        for filename in ("evaluator.py", "evaluation_protocol.py", "tracker.py"):
            source = Path(__file__).with_name(filename)
            self.hashes["@" + filename] = hashlib.sha256(source.read_bytes()).hexdigest()
        self.fingerprint = digest([p, self.hashes])
        if not validating:
            require(self.entry.get("digest") == self.fingerprint, "Protocol or evaluator changed; revalidate or create a new version")
        return self

    def score(self, truth, predictions):
        spec = self.spec["evaluation"]
        custom = None
        if spec["metric"] == "custom":
            # A trusted, project-local Python evaluator. Check the exact bytes before execution.
            path = checked_file(self.root, spec["file"])
            source = path.read_bytes()
            require(hashlib.sha256(source).hexdigest() == self.hashes[spec["file"]], "Evaluator changed")
            namespace = {"__file__": str(path), "__name__": "project_evaluator"}
            exec(compile(source, str(path), "exec"), namespace)
            custom = namespace.get("evaluate")
        if truth is None:
            return evaluator.self_test(spec, custom)
        return evaluator.evaluate(spec, truth, predictions, custom=custom)

    def validate(self):
        require(self.entry.get("status") in ("draft", "validating"), "Only drafts and validating versions can be checked")
        self.load(validating=True)
        resolve_model_spec(self.spec["baseline"]["model"], workspace_root=self.root)
        result = self.score(None, None)
        if self.entry.get("digest") != self.fingerprint:
            self.entry["candidates"] = {}
        self.entry.update(status="validating", digest=self.fingerprint, hashes=self.hashes, self_test=result)
        atomic_write_json(self.path, self.state)
        return self.report()

    def admit(self, candidate):
        expected = "validating" if candidate else "frozen"
        require(self.entry.get("status") == expected, f"Evaluation must be {expected} before this run")
        self.load()
        if not candidate:
            require(self.entry.get("approval") == self.approval(), "Frozen evidence changed")
        return self

    def approval(self):
        return digest([self.fingerprint, self.entry["candidates"]])

    def report(self):
        status = self.entry.get("status", "uninitialized")
        report = {"protocol_id": self.id, "status": status}
        if status not in ("validating", "frozen"):
            return report
        self.load()
        if status == "frozen":
            require(self.entry["approval"] == self.approval(), "Frozen evidence changed")
        b = self.spec["baseline"]
        candidates = self.entry["candidates"]
        scores = [x["score"] for x in candidates.values()]
        mean = sum(Decimal(str(value)) for value in scores) / len(scores) if scores else None
        missing = [i for i in self.spec["statistics"]["seeds"] if str(i) not in candidates]
        accepted = not missing and abs(mean - Decimal(str(b["reference"]))) <= Decimal(str(b["tolerance"]))
        report.update(protocol=self.spec, digest=self.fingerprint, self_test=self.entry["self_test"],
                      candidates=candidates, missing_seeds=missing, mean=float(mean) if scores else None,
                      std=statistics.stdev(scores) if len(scores) > 1 else None, passed=accepted,
                      approval_digest=self.approval() if accepted else None)
        return report

    def candidate(self, payload):
        require(payload["protocol_digest"] == self.fingerprint, "Protocol changed during candidate run")
        if payload["status"] != "completed":
            return
        key = str(payload["seed"])
        other = self.entry["candidates"]
        require(all(r["group"] == payload["evaluation_context"] for r in other.values()),
                "Inconsistent baseline conditions")
        require(all(r["trial"] == payload["trial_digest"] for r in other.values()),
                "Baseline seeds must share training parameters")
        require(key not in other, "Candidate already exists for this seed; use a new protocol for a new trial")
        other[key] = {"run_uid": payload["run_uid"], "result_path": payload["result_path"],
                      "group": payload["evaluation_context"], "score": payload["metrics"][payload["primary_metric"]],
                      "trial": payload["trial_digest"], "hash": digest(payload)}
        atomic_write_json(self.path, self.state)

    def approve(self, token):
        report = self.report()
        require(report.get("passed") and token and token == report["approval_digest"], "Missing or stale approval, or baseline outside tolerance")
        payloads = []
        for evidence in self.entry["candidates"].values():
            path = checked_file(self.root, evidence["result_path"])
            payload = json.loads(path.read_text(encoding="utf-8"))
            require(digest(payload) == evidence["hash"], "Candidate evidence changed")
            payloads.append(payload)
        if self.entry["status"] == "validating":
            self.entry.update(status="frozen", approval=token, frozen_at=now_iso(), snapshot=self.spec)
            atomic_write_json(self.path, self.state)
        else:
            require(self.entry["approval"] == token, "Approval mismatch")
        return payloads

    def retire(self, status, reason):
        require(status in ("archived", "invalidated") and reason.strip(), "Supply a reason")
        require(self.entry.get("status") in ("draft", "validating", "frozen"), "No active version")
        self.entry.update(status=status, reason=reason, retired_at=now_iso())
        atomic_write_json(self.path, self.state)
        return self.report()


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
