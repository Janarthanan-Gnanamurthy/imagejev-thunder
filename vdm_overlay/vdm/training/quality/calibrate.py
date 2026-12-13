# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Post-training calibration.

Two maps, both fit on held-out rows and never on the lockbox or on public
benchmark items:

* a temperature per question type and option count, with a pooled
  temperature per question type and one global temperature as fallbacks for
  shapes the calibration split never showed (for example ``claim|k=3`` or an
  8-option choice)
* a residual-stream head that multiplies that temperature by a positive
  factor predicted from the answer features

The head reads three option-logit statistics (log margin, normalised entropy,
log K) and, when the caller captured them, the four-layer readout residual
compressed by ``compress_residual`` into ``features``. A calibration split has
a few thousand rows, too few to fit one weight per hidden unit, so each layer
is reduced to its log RMS plus a fixed hashed sketch.

The head is the small form of the published residual calibrator: one positive
exponent per question, so the chosen option does not change. ``fit_calibrator``
keeps it only when it beats the plain temperature map on held-out calibration
NLL; otherwise the temperature map ships. A yes/no floor,
when enabled, lifts the winning side up to the floor and never crosses 0.5.
The shipped H2O default leaves that floor off; 0.801 is the documented
Decision Index value and is not applied unless a rule sets it.

Image answers in the H2O card use their own temperature of 1.0. This system
keeps per-type temperatures on visual decisions unless ``apply_image_temperature``
is set, because every Visual Jev question is an image question and a flat 1.0
would switch calibration off.
"""
from __future__ import annotations

import functools
import hashlib
import math

import numpy as np

RESIDUAL_LAYERS = (10, 16, 21, 26)
_T_GRID = np.logspace(math.log10(0.05), math.log10(8.0), 48)

# Residual feature format. Bump FEATURE_VERSION whenever compress_residual
# changes, so cached prediction rows with old features are scored again.
FEATURE_VERSION = 1
SKETCH_DIM = 32
SKETCH_SEED = 0
_LOG_M_CLIP = 2.0
_RIDGE_GRID = (1e-3, 1e-2, 1e-1, 1.0)
_MIN_HEAD_ROWS = 32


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


def fit_fallback_temperatures(records: list[dict]) -> dict:
    """Pooled temperatures for (qtype, K) shapes the per-type map lacks.

    Without these an unseen shape falls back to 1.0, which on an overconfident
    model means no calibration at all for that shape.
    """
    by_qtype: dict[str, list[tuple[np.ndarray, int]]] = {}
    pooled: list[tuple[np.ndarray, int]] = []
    for rec in records:
        row = (np.asarray(rec["logits"], dtype=np.float64), int(rec["label"]))
        by_qtype.setdefault(rec.get("qtype") or "choice", []).append(row)
        pooled.append(row)
    return {
        "per_qtype": {q: fit_temperature(rows) for q, rows in by_qtype.items()},
        "global_temperature": fit_temperature(pooled) if pooled else 1.0,
    }


def _temperature_of(
    rec: dict, per_type: dict[str, float], rules: dict, fallback: dict | None = None
) -> float:
    logits = np.asarray(rec["logits"], dtype=np.float64)
    if rules.get("apply_image_temperature") and (rec.get("modality") == "image"):
        return float(rules.get("image_temperature_documented", 1.0))
    qtype = rec.get("qtype") or "choice"
    key = type_key(qtype, logits.shape[0])
    if key in per_type:
        return float(per_type[key])
    fallback = fallback or {}
    per_qtype = fallback.get("per_qtype") or {}
    if qtype in per_qtype:
        return float(per_qtype[qtype])
    pooled = fallback.get("global_temperature")
    return float(pooled) if pooled is not None else 1.0


# --------------------------------------------------------------------------- #
# residual features
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=8)
def _sketch_matrix(hidden: int, dim: int, seed: int) -> np.ndarray:
    """A fixed signed bucket map from ``hidden`` units to ``dim`` buckets.

    Bucket and sign come from a splitmix64 hash of the unit index, so the map
    is identical on every machine and NumPy version and never has to be stored
    next to the calibrator.
    """
    with np.errstate(over="ignore"):
        x = np.arange(hidden, dtype=np.uint64) + np.uint64(seed + 1) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    bucket = (x % np.uint64(dim)).astype(np.int64)
    sign = np.where((x >> np.uint64(63)) & np.uint64(1), -1.0, 1.0)
    mat = np.zeros((hidden, dim), dtype=np.float64)
    mat[np.arange(hidden), bucket] = sign / math.sqrt(hidden / dim)
    mat.setflags(write=False)
    return mat


def compress_residual(
    residual,
    n_layers: int,
    dim: int = SKETCH_DIM,
    seed: int = SKETCH_SEED,
) -> np.ndarray:
    """Turn captured readout residuals into calibrator features.

    ``residual`` is ``[N, n_layers * hidden]``, the layers concatenated in the
    order ``VDM.capture_layers`` lists them. Each layer becomes its log RMS
    followed by a ``dim``-wide sketch of the RMS-normalised vector, giving
    ``[N, n_layers * (dim + 1)]``.
    """
    x = np.asarray(residual, dtype=np.float64)
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2 or x.shape[1] % int(n_layers):
        raise ValueError(f"residual of shape {x.shape} does not split into {n_layers} layers")
    hidden = x.shape[1] // int(n_layers)
    sketch = _sketch_matrix(hidden, int(dim), int(seed))
    parts = []
    for layer in range(int(n_layers)):
        h = x[:, layer * hidden:(layer + 1) * hidden]
        rms = np.sqrt(np.mean(h * h, axis=1)) + 1e-12
        parts.append(np.log(rms)[:, None])
        parts.append((h / rms[:, None]) @ sketch)
    return np.concatenate(parts, axis=1)


def _logit_stats(logits) -> list[float]:
    """Log top-two margin, entropy over log K, and log K of the raw option logits."""
    z = np.asarray(logits, dtype=np.float64)
    k = int(z.shape[0])
    if k < 2:
        return [0.0, 0.0, 0.0]
    top = np.sort(z)[-2:]
    p = softmax(z, 1.0)
    entropy = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))) / math.log(k)
    return [math.log1p(float(top[1] - top[0])), entropy, math.log(k)]


def _feature_spec(head: dict) -> dict:
    spec = head.get("feature_spec")
    if spec is None:
        # heads written before feature_spec read the raw features only
        return {"logit_stats": False, "residual_width": len(head.get("weight") or [])}
    return spec


def _head_vector(rec: dict, spec: dict) -> np.ndarray | None:
    parts: list[float] = []
    if spec.get("logit_stats"):
        parts.extend(_logit_stats(rec["logits"]))
    width = int(spec.get("residual_width") or 0)
    if width:
        feats = rec.get("features")
        if feats is None or len(feats) != width:
            return None
        parts.extend(float(v) for v in feats)
    return np.asarray(parts, dtype=np.float64) if parts else None


# --------------------------------------------------------------------------- #
# residual head
# --------------------------------------------------------------------------- #
def _pad_logits(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_max = max(len(rec["logits"]) for rec in records)
    z = np.zeros((len(records), k_max), dtype=np.float64)
    mask = np.zeros((len(records), k_max), dtype=bool)
    for i, rec in enumerate(records):
        k = len(rec["logits"])
        z[i, :k] = np.asarray(rec["logits"], dtype=np.float64)
        mask[i, :k] = True
    labels = np.asarray([int(rec["label"]) for rec in records], dtype=np.int64)
    return z, mask, labels


def _nll_and_grad(z: np.ndarray, mask: np.ndarray, labels: np.ndarray, log_t: np.ndarray):
    """Per-row NLL at temperature exp(log_t) and its derivative in log_t."""
    t = np.exp(log_t)
    s = np.where(mask, z / t[:, None], -np.inf)
    top = s.max(axis=1, keepdims=True)
    e = np.exp(s - top)
    total = e.sum(axis=1)
    rows = np.arange(z.shape[0])
    z_label = z[rows, labels]
    loss = top[:, 0] + np.log(total) - z_label / t
    p = e / total[:, None]
    expected = (p * z).sum(axis=1)  # padded z is 0 and padded p is 0
    # d/dT [lse(z/T) - z_y/T] = (z_y - E_p z) / T^2, and dT/dlogT = T
    grad = (z_label - expected) / t
    return loss, grad


def _fit_weights(
    xn: np.ndarray,
    z: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    base_log_t: np.ndarray,
    ridge: float,
    steps: int,
    lr: float,
) -> tuple[np.ndarray, float, float]:
    """Full-batch Adam on mean NLL + ridge, starting from the per-type map."""
    n, d = xn.shape
    weight = np.zeros(d)
    bias = 0.0
    m_w, v_w = np.zeros(d), np.zeros(d)
    m_b = v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_w, best_b, best = weight.copy(), bias, math.inf
    for step in range(1, int(steps) + 1):
        act = xn @ weight + bias
        log_m = np.clip(act, -_LOG_M_CLIP, _LOG_M_CLIP)
        loss, grad = _nll_and_grad(z, mask, labels, base_log_t + log_m)
        objective = float(loss.mean()) + 0.5 * ridge * float(weight @ weight)
        if objective < best:
            best, best_w, best_b = objective, weight.copy(), float(bias)
        g = grad * (np.abs(act) < _LOG_M_CLIP) / n
        g_w = xn.T @ g + ridge * weight
        g_b = float(g.sum())
        m_w = beta1 * m_w + (1 - beta1) * g_w
        v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
        m_b = beta1 * m_b + (1 - beta1) * g_b
        v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
        corr1, corr2 = 1 - beta1 ** step, 1 - beta2 ** step
        weight = weight - lr * (m_w / corr1) / (np.sqrt(v_w / corr2) + eps)
        bias = bias - lr * (m_b / corr1) / (math.sqrt(v_b / corr2) + eps)
    return best_w, best_b, best


def _inner_split(n_rows: int, records: list[dict], seed: int) -> np.ndarray:
    """Boolean mask of inner-train rows, image-grouped like ``split_records``."""
    keep = np.zeros(n_rows, dtype=bool)
    for i, rec in enumerate(records):
        key = str(rec.get("parent_image_id") or rec.get("id") or i)
        digest = hashlib.sha256(f"ridge:{seed}:{key}".encode()).hexdigest()
        keep[i] = int(digest[:8], 16) % 2 == 0
    return keep


def fit_residual_head(
    records: list[dict],
    per_type: dict[str, float],
    rules: dict | None = None,
    steps: int = 400,
    lr: float = 0.05,
    ridge: float | None = None,
    seed: int = 0,
    fallback: dict | None = None,
) -> dict:
    """Predict a positive multiplier on the per-type temperature.

    ``T = T_type * exp(clip(w · x + b, ±2))``. ``x`` is the logit statistics
    plus the residual features when every record carries them. At
    initialization w and b are zero, so the head starts as the per-type map.
    Features are standardized on the fit rows. With ``ridge=None`` the ridge
    strength is picked on an image-grouped inner split of these rows.
    """
    rules = rules or {}
    temperature_head = {"kind": "temperature", "per_type": per_type, **(fallback or {}), "bias": 0.0, "weight": []}
    if len(records) < _MIN_HEAD_ROWS:
        return temperature_head
    widths = {len(rec["features"]) if rec.get("features") is not None else 0 for rec in records}
    residual_width = widths.pop() if len(widths) == 1 else 0
    spec = {
        "logit_stats": True,
        "residual_width": int(residual_width),
        "layers": list(rules.get("residual_layers") or RESIDUAL_LAYERS),
        "sketch_dim": SKETCH_DIM,
        "sketch_seed": SKETCH_SEED,
        "feature_version": FEATURE_VERSION,
    }
    x = np.stack([_head_vector(rec, spec) for rec in records])
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    xn = (x - mean) / std
    base_log_t = np.log(np.asarray(
        [_temperature_of(rec, per_type, rules, fallback) for rec in records], dtype=np.float64
    ))
    z, mask, labels = _pad_logits(records)

    if ridge is None:
        ridge = 1e-2
        inner = _inner_split(len(records), records, seed)
        if inner.sum() >= _MIN_HEAD_ROWS // 2 and (~inner).sum() >= _MIN_HEAD_ROWS // 2:
            best = math.inf
            for candidate in _RIDGE_GRID:
                w, b, _ = _fit_weights(xn[inner], z[inner], mask[inner], labels[inner],
                                       base_log_t[inner], candidate, steps, lr)
                log_m = np.clip(xn[~inner] @ w + b, -_LOG_M_CLIP, _LOG_M_CLIP)
                val, _ = _nll_and_grad(z[~inner], mask[~inner], labels[~inner], base_log_t[~inner] + log_m)
                if float(val.mean()) < best:
                    best, ridge = float(val.mean()), candidate

    weight, bias, fit_nll = _fit_weights(xn, z, mask, labels, base_log_t, float(ridge), steps, lr)
    return {
        "kind": "residual",
        "per_type": per_type,
        **(fallback or {}),
        "layers": spec["layers"],
        "feature_spec": spec,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weight": weight.tolist(),
        "bias": float(bias),
        "ridge": float(ridge),
        "fit_nll": float(fit_nll),
    }


def head_needs_residual(head: dict | None) -> bool:
    """True when ``head`` reads captured residual features at inference."""
    if not head or head.get("kind") != "residual" or not head.get("weight"):
        return False
    return int(_feature_spec(head).get("residual_width") or 0) > 0


def temperature_for(rec: dict, head: dict, rules: dict | None = None) -> float:
    rules = rules or {}
    per_type = head.get("per_type") or {}
    base = _temperature_of(rec, per_type, rules, head)
    if head.get("kind") != "residual" or not head.get("weight"):
        return base
    x = _head_vector(rec, _feature_spec(head))
    weight = np.asarray(head["weight"], dtype=np.float64)
    if x is None or x.shape != weight.shape:
        return base
    mean = np.asarray(head["mean"], dtype=np.float64)
    std = np.asarray(head["std"], dtype=np.float64)
    log_m = float(np.clip(((x - mean) / std) @ weight + float(head["bias"]), -_LOG_M_CLIP, _LOG_M_CLIP))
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
    nlls = []
    for rec in records:
        probs = probabilities(rec, head, rules)
        top = int(np.argmax(probs))
        conf.append(float(probs[top]))
        correct.append(1.0 if top == int(rec["label"]) else 0.0)
        nlls.append(-math.log(max(float(probs[int(rec["label"])]), 1e-12)))
    return {
        "n": len(records),
        "accuracy": float(np.mean(correct)) if correct else 0.0,
        "ece": expected_calibration_error(
            np.asarray(conf), np.asarray(correct), int(rules.get("ece_bins", 10))
        ),
        "nll": float(np.mean(nlls)) if nlls else 0.0,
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
    """Fit on one half of a calibration pool and score the other half.

    Two candidates are fit on the same half: the temperature map (per type,
    with pooled fallbacks) and the residual head on top of it. The head ships
    only if its held-out NLL is lower. Picking the better of two on the held
    half makes its reported numbers slightly optimistic; the lockbox, which
    the calibrator never sees, is the unbiased check.
    """
    rules = rules or {}
    fit_rows, held = split_records(records, seed=seed)
    if len(fit_rows) < 4 or len(held) < 4:
        fit_rows, held = records, records
        held_out = False
    else:
        held_out = True
    per_type = fit_per_type_temperatures(fit_rows)
    fallback = fit_fallback_temperatures(fit_rows)
    head = {"kind": "temperature", "per_type": per_type, **fallback, "bias": 0.0, "weight": []}
    measured = score_calibration(held, head, rules)
    candidates = {"temperature": dict(measured)}
    residual = fit_residual_head(fit_rows, per_type, rules, seed=seed, fallback=fallback)
    if residual.get("kind") == "residual":
        scored = score_calibration(held, residual, rules)
        candidates["residual"] = dict(scored)
        if scored["nll"] < measured["nll"]:
            head, measured = residual, scored
    measured["held_out"] = held_out
    measured["fit_n"] = len(fit_rows)
    measured["kind"] = head["kind"]
    return {"head": head, "measured": measured, "candidates": candidates}
