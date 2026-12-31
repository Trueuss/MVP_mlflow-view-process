"""Local evaluation approval, immutable version identity and experiment admission."""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from decimal import Decimal
from pathlib import Path

from . import evaluator
from .evaluation_rules import check_run, check_spec, context, controls, digest, require
from .utils import atomic_write_json, now_iso
from .versions import EVALUATION_VERSION, check_version, evaluation_hashes
from .workspace import resolve_model_spec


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


class Protocol:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.folder = self.root / "configs/protocols"
        self.path = self.folder / "state.json"
        require(self.folder.resolve() == self.folder and not self.path.is_symlink(), "Linked protocol state")
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"versions": {}}
        require(isinstance(self.state, dict) and isinstance(self.state.get("versions"), dict),
                "Invalid protocol state")
        self.id = self.state.get("active")
        require(not self.state["versions"] or isinstance(self.id, str) and self.id in self.state["versions"],
                "Active protocol missing from state")
        for item in self.state["versions"].values():
            require(isinstance(item, dict) and item.get("status") in
                    ("draft", "validating", "frozen", "invalidated", "archived"), "Invalid protocol entry")
            check_version(item, "evaluation_version", EVALUATION_VERSION)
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
        self.state["versions"][name] = {"status": "draft", "evaluation_version": EVALUATION_VERSION}
        atomic_write_json(self.path, self.state)
        return {"protocol_id": name, "status": "draft"}

    def load(self, *, validating=False):
        require(self.id and re.fullmatch(r"[\w-]+", self.id), "Initialize an evaluation protocol first")
        self.spec = p = read_yaml(checked_file(self.root, f"configs/protocols/{self.id}.yaml"))
        require(p.get("protocol_id") == self.id, "Protocol ID mismatch")
        check_spec(p)
        e = p["evaluation"]
        files = list(p.get("locked_files", []))
        if e["metric"] == "custom":
            files.append(e["file"])
        require(all(isinstance(name, str) and not name.startswith("@") for name in files),
                "File names starting with @ are reserved for framework fingerprints")
        self.hashes = {name: hashlib.sha256(checked_file(self.root, name).read_bytes()).hexdigest()
                       for name in files}
        self.hashes.update(evaluation_hashes(self.entry))
        if not validating:
            require(self.entry.get("hashes") == self.hashes, "Protocol or evaluator changed")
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
        if self.entry["status"] == "draft":
            self.entry["evaluation_version"] = EVALUATION_VERSION
        self.load(validating=True)
        resolve_model_spec(self.spec["baseline"]["model"], workspace_root=self.root)
        result = self.score(None, None)
        if self.entry.get("digest") != self.fingerprint:
            self.entry["candidates"] = {}
        self.entry.update(status="validating", digest=self.fingerprint, hashes=self.hashes, self_test=result)
        atomic_write_json(self.path, self.state)
        return self.report()

    def admit(self, candidate, *, allow_pending=False):
        expected = "validating" if candidate else "frozen"
        require(self.entry.get("status") == expected, f"Evaluation must be {expected} before this run")
        self.load()
        if not candidate:
            require(self.entry.get("approval") == self.approval() and self.entry.get("snapshot") == self.spec,
                    "Frozen evidence changed")
        self.verified_candidates()
        require(allow_pending or not self.entry.get("freeze_pending"),
                "Baseline registration incomplete. Review research eval status before retrying freeze.")
        return self

    def approval(self):
        return digest([self.fingerprint, self.entry["candidates"]])

    def report(self):
        status = self.entry.get("status", "uninitialized")
        report = {"protocol_id": self.id, "status": status,
                  "evaluation_version": self.entry.get("evaluation_version", 1) if self.id else None}
        if status not in ("validating", "frozen"):
            return report
        self.admit(candidate=status == "validating", allow_pending=True)
        if self.entry.get("freeze_pending"):
            report["status"] = "freeze_pending"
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

    def verified_candidates(self):
        payloads = []
        for evidence in self.entry["candidates"].values():
            path = checked_file(self.root, evidence["result_path"])
            payload = json.loads(path.read_text(encoding="utf-8"))
            require(digest(payload) == evidence["hash"], "Candidate evidence changed")
            payloads.append(payload)
        return payloads

    def check_registration(self, rows, sync_state):
        """Allow missing rows only during a recorded, unfinished freeze."""
        indexed = {r["run_uid"]: r for r in rows}
        missing = []
        for seed, candidate in self.entry["candidates"].items():
            uid = candidate["run_uid"]
            row = indexed.get(uid)
            if row is None:
                require(uid not in sync_state and self.entry.get("freeze_pending"),
                        "Missing verified baseline. Check approval and ledger.")
                missing.append(seed)
                continue
            require(row.get("verified_baseline") and row.get("status") == "completed"
                    and row.get("protocol_digest") == self.fingerprint,
                    "Invalid verified baseline. Check approval and ledger.")
        return missing

    def approve(self, token):
        report = self.report()
        require(report.get("passed") and token and token == report["approval_digest"], "Missing or stale approval, or baseline outside tolerance")
        payloads = self.verified_candidates()
        if self.entry["status"] == "validating":
            self.entry.update(status="frozen", approval=token, frozen_at=now_iso(), snapshot=self.spec,
                              freeze_pending=True)
            atomic_write_json(self.path, self.state)
        else:
            require(self.entry["approval"] == token, "Approval mismatch")
        return payloads

    def retire(self, status, reason):
        require(not self.entry.get("freeze_pending"), "Complete baseline registration first")
        require(status in ("archived", "invalidated") and reason.strip(), "Supply a reason")
        require(self.entry.get("status") in ("draft", "validating", "frozen"), "No active version")
        self.entry.update(status=status, reason=reason, retired_at=now_iso())
        atomic_write_json(self.path, self.state)
        return self.report()
