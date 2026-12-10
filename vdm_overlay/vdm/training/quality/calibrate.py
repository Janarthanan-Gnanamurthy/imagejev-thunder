# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Post-training calibration.

Two maps, both fit on held-out rows and never on the lockbox or on public
benchmark items:

* a temperature per question type and option count
* a residual-stream head that multiplies that temperature by a positive
  factor predicted from the answer features (the four-layer residual at the
  readout, pooled by the caller into ``features``)

The head is the small form of the published residual calibrator: one positive
exponent per question, so the chosen option does not change. A yes/no floor,
when enabled, lifts the winning side up to the floor and never crosses 0.5.
The shipped H2O default leaves that floor off; 0.801 is the documented
Decision Index value and is not applied unless a rule sets it.

Image answers in the H2O card use their own temperature of 1.0. This system
keeps per-type temperatures on visual decisions unless ``apply_image_temperature``
is set, because every Visual Jev question is an image question and a flat 1.0
would switch calibration off.
"""
from __future__ import annotations

import math

import numpy as np

RESIDUAL_LAYERS = (10, 16, 21, 26)
_T_GRID = np.logspace(math.log10(0.05), math.log10(8.0), 48)


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def nll(logits: np.ndarray, label: int, temperature: float) -> float:
    p = softmax(logits, temperature)
    return float(-math.log(max(float(p[int(label)]), 1e-12)))


def argmax(logits: np.ndarray) -> int:
    return int(np.argmax(np.asarray(logits, dtype=np.float64)))


def type_key(qtype: str, n_options: int) -> str:
    return f"{qtype}|k={int(n_options)}"


def fit_temperature(rows: list[tuple[np.ndarray, int]], grid: np.ndarray | None = None) -> float:
    """Grid-search one temperature. Returns 1 when the group is too small to fit."""
    if len(rows) < 2:
        return 1.0
    grid = _T_GRID if grid is None else grid
    best_t = 1.0
    best = math.inf
    for temperature in grid:
        total = 0.0
        for logits, label in rows:
            total += nll(logits, label, float(temperature))
        if total < best:
            best = total
            best_t = float(temperature)
    return best_t


def fit_per_type_temperatures(records: list[dict]) -> dict[str, float]:
    groups: dict[str, list[tuple[np.ndarray, int]]] = {}
    for rec in records:
        logits = np.asarray(rec["logits"], dtype=np.float64)
        key = type_key(rec.get("qtype") or "choice", logits.shape[0])
        groups.setdefault(key, []).append((logits, int(rec["label"])))
    return {key: fit_temperature(rows) for key, rows in groups.items()}


def _temperature_of(rec: dict, per_type: dict[str, float], rules: dict) -> float:
    logits = np.asarray(rec["logits"], dtype=np.float64)
    if rules.get("apply_image_temperature") and (rec.get("modality") == "image"):
        return float(rules.get("image_temperature_documented", 1.0))
    key = type_key(rec.get("qtype") or "choice", logits.shape[0])
    return float(per_type.get(key, 1.0))


def fit_residual_head(
    records: list[dict],
    per_type: dict[str, float],
    rules: dict | None = None,
    steps: int = 200,
    lr: float = 0.05,
    ridge: float = 1e-3,
    seed: int = 0,
) -> dict:
    """Predict a positive multiplier on the per-type temperature.

    ``T = T_type * exp(clip(w · x + b))``. At initialization w and b are zero,
    so the head starts as the per-type map. Features are standardized on the
    fit rows.
    """
    rules = rules or {}
    if not records or "features" not in records[0]:
        return {"kind": "temperature", "per_type": per_type, "bias": 0.0, "weight": []}
    x = np.asarray([rec["features"] for rec in records], dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 4:
        return {"kind": "temperature", "per_type": per_type, "bias": 0.0, "weight": []}
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xn = (x - mean) / std
    rng = np.random.default_rng(seed)
    weight = rng.normal(0.0, 1e-3, size=xn.shape[1])
    bias = 0.0
    base = np.asarray(
        [_temperature_of(rec, per_type, rules) for rec in records], dtype=np.float64
    )
    logits = [np.asarray(rec["logits"], dtype=np.float64) for rec in records]
    labels = [int(rec["label"]) for rec in records]

    def loss_at(w: np.ndarray, b: float) -> float:
        log_m = np.clip(xn @ w + b, -2.0, 2.0)
        total = 0.0
        for i in range(len(records)):
            total += nll(logits[i], labels[i], base[i] * math.exp(float(log_m[i])))
        total = total / len(records)
        total += 0.5 * ridge * float(w @ w)
        return total

    best_w, best_b = weight.copy(), bias
    best = loss_at(best_w, best_b)
    for _ in range(steps):
        log_m = np.clip(xn @ weight + bias, -2.0, 2.0)
        grad_w = ridge * weight
        grad_b = 0.0
        for i in range(len(records)):
            temperature = base[i] * math.exp(float(log_m[i]))
            # dNLL/dT via a symmetric difference, then chain through log multiplier
            eps = 1e-3 * max(1.0, temperature)
            d_nll = (nll(logits[i], labels[i], temperature + eps) - nll(logits[i], labels[i], temperature - eps)) / (2 * eps)
            d_logm = d_nll * temperature  # dT/d(log m) = T
            if abs(float(log_m[i])) >= 2.0:
                d_logm = 0.0
            grad_w = grad_w + (d_logm / len(records)) * xn[i]
            grad_b += d_logm / len(records)
        weight = weight - lr * grad_w
        bias = bias - lr * grad_b
        current = loss_at(weight, bias)
        if current < best:
            best = current
            best_w, best_b = weight.copy(), float(bias)
    return {
        "kind": "residual",
        "per_type": per_type,
        "layers": list(RESIDUAL_LAYERS),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weight": best_w.tolist(),
        "bias": float(best_b),
        "fit_nll": best,
    }


def temperature_for(rec: dict, head: dict, rules: dict | None = None) -> float:
    rules = rules or {}
    per_type = head.get("per_type") or {}
    base = _temperature_of(rec, per_type, rules)
    if head.get("kind") != "residual" or not head.get("weight"):
        return base
    if "features" not in rec:
        return base
    x = np.asarray(rec["features"], dtype=np.float64)
    mean = np.asarray(head["mean"], dtype=np.float64)
    std = np.asarray(head["std"], dtype=np.float64)
    weight = np.asarray(head["weight"], dtype=np.float64)
    if x.shape != weight.shape:
        return base
    log_m = float(np.clip(((x - mean) / std) @ weight + float(head["bias"]), -2.0, 2.0))
    return float(base * math.exp(log_m))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return softmax(logits, temperature)


def apply_noul_floor(prob_true: float, floor: float | None) -> float:
    """Lift the winning yes/no side up to ``floor`` without crossing 0.5.

    ``prob_true`` is the probability of the true/yes side. A null floor leaves
    the probability unchanged, which is the shipped default.
    """
    p = float(prob_true)
    if floor is None:
        return p
    floor = float(floor)
    if floor < 0.5 or floor > 1.0:
        raise ValueError("yes/no floor must lie in [0.5, 1]")
    if p > 0.5:
        return max(p, floor)
    if p < 0.5:
        return min(p, 1.0 - floor)
    return p


def probabilities(rec: dict, head: dict, rules: dict | None = None) -> np.ndarray:
    rules = rules or {}
    logits = np.asarray(rec["logits"], dtype=np.float64)
    probs = apply_temperature(logits, temperature_for(rec, head, rules))
    floor = rules.get("noul_floor")
    qtype = rec.get("qtype")
    if qtype == "noul" and floor is not None and probs.shape[0] == 2:
        # Option 0 is the true/yes side in this routine's noul records.
        yes = apply_noul_floor(float(probs[0]), floor)
        probs = np.asarray([yes, 1.0 - yes], dtype=np.float64)
    return probs


def preserves_argmax(records: list[dict], head: dict, rules: dict | None = None) -> bool:
    rules = rules or {}
    for rec in records:
        logits = np.asarray(rec["logits"], dtype=np.float64)
        if argmax(logits) != int(np.argmax(probabilities(rec, head, rules))):
            return False
    return True


def expected_calibration_error(
    conf: np.ndarray,
    correct: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Top-label ECE over equal-width bins. Empty bins contribute nothing."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = 0.0
    n = conf.size
    for i in range(int(n_bins)):
        if i == n_bins - 1:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        total += (count / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def score_calibration(records: list[dict], head: dict, rules: dict | None = None) -> dict:
    rules = rules or {}
    conf = []
    correct = []
    for rec in records:
        probs = probabilities(rec, head, rules)
        top = int(np.argmax(probs))
        conf.append(float(probs[top]))
        correct.append(1.0 if top == int(rec["label"]) else 0.0)
    return {
        "n": len(records),
        "accuracy": float(np.mean(correct)) if correct else 0.0,
        "ece": expected_calibration_error(
            np.asarray(conf), np.asarray(correct), int(rules.get("ece_bins", 10))
        ),
        "argmax_preserved": preserves_argmax(records, head, rules),
    }


def split_records(records: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Hold questions that share a parent image on the same side of the split."""
    import hashlib

    fit, eval_rows = [], []
    for rec in records:
        key = str(rec.get("parent_image_id") or rec.get("id") or id(rec))
        digest = hashlib.sha256(f"calib:{seed}:{key}".encode()).hexdigest()
        if int(digest[:8], 16) % 2 == 0:
            fit.append(rec)
        else:
            eval_rows.append(rec)
    return fit, eval_rows


def records_from_predictions(rows: list[dict]) -> list[dict]:
    """Turn ``predict.py`` rows into calibrator records.

    Logits are the LM-head option scores the deployed system reads. Residual
    features are copied through when a dump added them; without them the fit
    is the per-type temperature only.
    """
    records = []
    for row in rows:
        if row.get("error") or row.get("label") is None or "lm_option_logits" not in row:
            continue
        rec = {
            "id": row.get("item_id"),
            "parent_image_id": row.get("parent_image_id") or row.get("item_id"),
            "qtype": row.get("qtype") or "choice",
            "label": int(row["label"]),
            "logits": list(row["lm_option_logits"]),
            "modality": row.get("modality") or "image",
        }
        if row.get("features") is not None:
            rec["features"] = list(row["features"])
        records.append(rec)
    return records


def fit_calibrator(records: list[dict], rules: dict | None = None, seed: int = 0) -> dict:
    """Fit on one half of a calibration pool and score the other half."""
    rules = rules or {}
    fit_rows, held = split_records(records, seed=seed)
    if len(fit_rows) < 4 or len(held) < 4:
        fit_rows, held = records, records
        held_out = False
    else:
        held_out = True
    per_type = fit_per_type_temperatures(fit_rows)
    head = fit_residual_head(fit_rows, per_type, rules, seed=seed)
    measured = score_calibration(held, head, rules)
    measured["held_out"] = held_out
    measured["fit_n"] = len(fit_rows)
    return {"head": head, "measured": measured}
