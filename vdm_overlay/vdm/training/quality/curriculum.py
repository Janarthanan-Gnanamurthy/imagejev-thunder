# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Curriculum with replay.

The stage sizes are the published H2O-Lightning-4B counts: a text foundation
(126,232), a text stage with replay (51,220), then three image-inclusive mixes
(360,217, then 992,789, then 692,693). Together those are 2,223,151 examples,
of which 29,023 are replays of earlier stages.

Use-case and question-type targets are the published three-stage table.
Claim questions count toward choice: they are forced-choice decisions. Box
questions stay in the choice bucket unless the pool actually contains box
rows, in which case image stages reserve the published 3.5% box share.

The card says the two later image mixes were amended and does not publish the
deltas. Those stages therefore keep the same targets and differ by seed and
by the replay pool, which grows as earlier stages finish. When a corpus has
no text-only rows (the Visual Jev training sets are images), text stages use
the full pool and the manifest records that fallback. Targets the corpus
cannot meet are renormalized over the rows that exist and listed as a gap,
not filled with invented labels.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

# Published example counts. Replay mass is 29023 / 2223151.
PHASE_COUNTS = {
    "text_foundation": 126_232,
    "text_replay": 51_220,
    "image_mix": 360_217,
    "image_amend_1": 992_789,
    "image_amend_2": 692_693,
}
PUBLISHED_TOTAL = 2_223_151
PUBLISHED_REPLAYS = 29_023

# Published stage tables. Rounding in the source card leaves some columns at
# 0.99 or 1.01; the sampler renormalizes.
USE_BROAD = {
    "rules": 0.34,
    "maths": 0.24,
    "games": 0.23,
    "everyday": 0.08,
    "support": 0.06,
    "safety": 0.06,
}
USE_FOCUSED = {
    "rules": 0.49,
    "maths": 0.41,
    "games": 0.02,
    "everyday": 0.01,
    "support": 0.04,
    "safety": 0.03,
}
USE_FINAL = {
    "rules": 0.36,
    "maths": 0.15,
    "games": 0.06,
    "everyday": 0.15,
    "support": 0.16,
    "safety": 0.09,
    "coding": 0.03,
    "finance": 0.01,
}
Q_BROAD = {"choice": 0.62, "noul": 0.23, "score": 0.14}
Q_FOCUSED = {"choice": 0.62, "noul": 0.29, "score": 0.09}
Q_FINAL = {"choice": 0.46, "noul": 0.34, "score": 0.20}
BOX_SHARE = 0.035

PHASES = (
    {"name": "text_foundation", "modality": "text", "replay": False, "use": USE_BROAD, "qtype": Q_BROAD},
    {"name": "text_replay", "modality": "text", "replay": True, "use": USE_FOCUSED, "qtype": Q_FOCUSED},
    {"name": "image_mix", "modality": "image", "replay": True, "use": USE_FINAL, "qtype": Q_FINAL},
    {"name": "image_amend_1", "modality": "image", "replay": True, "use": USE_FINAL, "qtype": Q_FINAL},
    {"name": "image_amend_2", "modality": "image", "replay": True, "use": USE_FINAL, "qtype": Q_FINAL},
)


def published_replay_share() -> float:
    return PUBLISHED_REPLAYS / PUBLISHED_TOTAL


def infer_use_case(item: dict) -> str:
    meta = item.get("meta") or {}
    if meta.get("use_case"):
        return str(meta["use_case"])
    blob = f"{item.get('task_family') or ''} {item.get('source') or ''}".lower()
    text = f"{item.get('instruction') or ''} {item.get('shared_context') or ''}".lower()
    if any(k in blob or k in text for k in ("ticket", "support", "inbox")):
        return "support"
    if any(k in blob or k in text for k in ("safety", "harmful", "refuse")):
        return "safety"
    if any(k in blob or k in text for k in ("code", "python", "function", "sql")):
        return "coding"
    if any(k in blob or k in text for k in ("price", "invoice", "finance", "payment")):
        return "finance"
    if any(k in blob or k in text for k in ("game", "chess", "simulation")):
        return "games"
    if item.get("qtype") == "claim" or any(k in blob for k in ("snli", "claim", "nli", "policy", "contract")):
        return "rules"
    if item.get("qtype") == "score" or any(
        k in text for k in ("how many", "count", "percent", "probability", "date")
    ):
        return "maths"
    return "everyday"


def infer_modality(item: dict) -> str:
    meta = item.get("meta") or {}
    if meta.get("modality") in ("text", "image"):
        return str(meta["modality"])
    if item.get("image_path"):
        return "image"
    return "text"


def annotate(item: dict) -> dict:
    """Copy a row and record the fields the curriculum samples on."""
    out = dict(item)
    meta = dict(item.get("meta") or {})
    meta["use_case"] = infer_use_case(item)
    meta["modality"] = infer_modality(item)
    meta["language"] = str(meta.get("language") or "en")
    out["meta"] = meta
    return out


def allocate_steps(total: int, counts: dict[str, int] | None = None) -> dict[str, int]:
    """Spread ``total`` updates across phases in proportion to the published counts."""
    counts = dict(counts or PHASE_COUNTS)
    names = [phase["name"] for phase in PHASES]
    raw_counts = [counts[name] for name in names]
    denom = float(sum(raw_counts))
    shares = [c / denom for c in raw_counts]
    if total < len(names):
        raise ValueError(f"need at least {len(names)} steps, got {total}")
    floors = [max(1, int(math.floor(total * share))) for share in shares]
    # floor already applied a minimum, so the sum can overshoot
    while sum(floors) > total:
        idx = max(range(len(floors)), key=lambda i: (floors[i], shares[i]))
        if floors[idx] == 1:
            break
        floors[idx] -= 1
    while sum(floors) < total:
        idx = max(range(len(floors)), key=lambda i: (shares[i] - floors[i] / total, shares[i]))
        floors[idx] += 1
    return dict(zip(names, floors))


def _largest_remainder(n: int, weights: dict[str, float]) -> dict[str, int]:
    if n <= 0 or not weights:
        return {k: 0 for k in weights}
    total = float(sum(max(0.0, v) for v in weights.values()))
    if total <= 0:
        weights = {k: 1.0 for k in weights}
        total = float(len(weights))
    raw = {k: n * (max(0.0, float(v)) / total) for k, v in weights.items()}
    floors = {k: int(math.floor(raw[k])) for k in raw}
    left = n - sum(floors.values())
    order = sorted(raw, key=lambda k: (raw[k] - floors[k], k), reverse=True)
    for key in order:
        if left <= 0:
            break
        floors[key] += 1
        left -= 1
    return floors


def _mix_bucket(item: dict, q_targets: dict[str, float]) -> str:
    qtype = item.get("qtype")
    if qtype == "box" and "box" in q_targets:
        return "box"
    if qtype in ("noul", "score") and qtype in q_targets:
        return qtype
    return "choice"


def _draw(pool: list[dict], k: int, rng: random.Random) -> list[dict]:
    if k <= 0 or not pool:
        return []
    return [pool[rng.randrange(len(pool))] for _ in range(k)]


def sample_mixture(
    pool: list[dict],
    n: int,
    rng: random.Random,
    q_targets: dict[str, float],
    use_targets: dict[str, float],
) -> tuple[list[dict], dict]:
    """Draw ``n`` rows with replacement matching the two published margins."""
    targets = dict(q_targets)
    has_box = any(it.get("qtype") == "box" for it in pool)
    if has_box and "box" not in targets:
        targets["box"] = BOX_SHARE
        if "choice" in targets:
            targets["choice"] = max(0.0, targets["choice"] - BOX_SHARE)
    buckets: dict[str, list[dict]] = defaultdict(list)
    for item in pool:
        buckets[_mix_bucket(item, targets)].append(item)
    present = {k: v for k, v in targets.items() if buckets.get(k)}
    missing = sorted(k for k in targets if k not in present)
    if not present:
        present = {"choice": 1.0}
        buckets["choice"] = list(pool)
        missing = sorted(targets)
    quotas = _largest_remainder(n, present)
    picked: list[dict] = []
    for qtype, quota in quotas.items():
        rows = buckets.get(qtype) or []
        by_use: dict[str, list[dict]] = defaultdict(list)
        for item in rows:
            by_use[item["meta"]["use_case"]].append(item)
        use_weights = {use: float(use_targets.get(use, 0.0)) for use in by_use}
        if sum(use_weights.values()) <= 0:
            use_weights = {use: 1.0 for use in by_use}
        for use, u_quota in _largest_remainder(quota, use_weights).items():
            picked.extend(_draw(by_use[use], u_quota, rng))
    rng.shuffle(picked)
    return picked, {"missing_qtypes": missing, "quotas": quotas}


def _prefer(pool: list[dict], modality: str, minimum: int = 8) -> tuple[list[dict], bool]:
    preferred = [it for it in pool if it["meta"]["modality"] == modality]
    if len(preferred) >= minimum:
        return preferred, False
    return list(pool), True


def build_curriculum(
    items: list[dict],
    steps: int,
    batch_size: int,
    seed: int,
    replay_share: float | None = None,
) -> list[dict]:
    """Return one stage dict per phase: name, items, steps, report."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    annotated = [annotate(it) for it in items]
    step_of = allocate_steps(steps)
    share = published_replay_share() if replay_share is None else float(replay_share)
    history: list[dict] = []
    stages: list[dict] = []
    for index, phase in enumerate(PHASES):
        n_steps = step_of[phase["name"]]
        n_rows = max(batch_size, n_steps * batch_size)
        pool, fell_back = _prefer(annotated, phase["modality"])
        rng = random.Random(seed + index * 1009)
        n_replay = int(round(n_rows * share)) if phase["replay"] and history else 0
        n_replay = min(n_replay, n_rows)
        fresh, mix_report = sample_mixture(
            pool, n_rows - n_replay, rng, dict(phase["qtype"]), dict(phase["use"])
        )
        replay_rows = _draw(history, n_replay, rng) if n_replay else []
        rows = fresh + replay_rows
        rng.shuffle(rows)
        history.extend(fresh)
        stages.append(
            {
                "name": phase["name"],
                "steps": n_steps,
                "items": rows,
                "report": {
                    "modality": phase["modality"],
                    "modality_fallback": fell_back,
                    "pool": len(pool),
                    "rows": len(rows),
                    "replay_rows": len(replay_rows),
                    "replay_share": share if phase["replay"] else 0.0,
                    "published_replay_share": published_replay_share(),
                    **mix_report,
                },
            }
        )
    return stages
