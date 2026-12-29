"""Validation-only metrics for class IDs or scalar regression predictions."""
from __future__ import annotations

import math
import statistics
from typing import Any, Mapping

from .utils import is_finite_number


def evaluate(spec: Mapping[str, Any], truth, predictions, *, custom=None) -> float:
    """Consume predictions in memory. Persist only the scalar validation metric."""
    actual, predicted = list(truth), list(predictions)
    if not actual or len(actual) != len(predicted):
        raise ValueError("Expected non-empty, aligned truth and prediction sequences")
    kind = spec["metric"]
    pairs = list(zip(actual, predicted))
    if kind == "custom":
        if not callable(custom):
            raise ValueError("Custom evaluator must define evaluate(truth, predictions)")
        score = custom(actual, predicted)
    elif kind in {"accuracy", "macro_f1"}:
        if not all(type(x) in (str, int) for x in actual + predicted):
            raise ValueError("Classification requires integer or string class IDs")
        if kind == "accuracy":
            score = sum(a == p for a, p in pairs) / len(pairs)
        else:
            labels = spec.get("labels")
            if not isinstance(labels, list) or not labels or not all(type(x) in (str, int) for x in labels):
                raise ValueError("macro_f1 requires fixed labels")
            if len(set(labels)) != len(labels) or set(actual + predicted) - set(labels):
                raise ValueError("Duplicate labels or unknown class ID")
            scores = []
            for label in labels:
                tp = sum(a == p == label for a, p in pairs)
                denom = actual.count(label) + predicted.count(label)
                scores.append(2 * tp / denom if denom else 0.0)
            score = statistics.fmean(scores)
    elif kind in {"mae", "mse"}:
        if not all(is_finite_number(x) for x in actual + predicted):
            raise ValueError("Regression requires finite scalar values")
        score = statistics.fmean(abs(a - p) if kind == "mae" else (a - p) ** 2 for a, p in pairs)
    else:
        raise ValueError(f"Unknown evaluator: {kind}")
    if not is_finite_number(score):
        raise ValueError("Evaluator must return a finite number")
    return float(score)


def self_test(spec, custom=None):
    check = spec["check"]
    result = evaluate(spec, check["truth"], check["predictions"], custom=custom)
    if not is_finite_number(check["expected"]) or not math.isclose(
            result, check["expected"], rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Evaluator self-test failed: expected {check['expected']}, got {result}")
    return result
