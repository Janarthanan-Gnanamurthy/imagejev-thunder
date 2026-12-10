# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Label-share balancing.

Targets are aggregate shares, never evaluation rows. H2O set some families
from the Decision Index test-suite label shares (and, for a few families, the
average of the source training share and that test-suite share). Pass those
published shares in a JSON object. Families without a target keep their
natural shares.
"""
from __future__ import annotations

import random
from collections import defaultdict

from vdm.data.schema import CLAIM_LABELS


def gold_name(item: dict) -> str:
    if item.get("qtype") == "claim":
        return CLAIM_LABELS[int(item["label"])]
    return str(item["candidates"][int(item["label"])])


def _largest_remainder(n: int, weights: dict[str, float]) -> dict[str, int]:
    if n <= 0 or not weights:
        return {k: 0 for k in weights}
    total = float(sum(weights.values()))
    if total <= 0:
        weights = {k: 1.0 for k in weights}
        total = float(len(weights))
    raw = {k: n * (float(v) / total) for k, v in weights.items()}
    floors = {k: int(raw[k]) for k in raw}
    left = n - sum(floors.values())
    order = sorted(raw, key=lambda k: (raw[k] - floors[k], k), reverse=True)
    for key in order:
        if left <= 0:
            break
        floors[key] += 1
        left -= 1
    return floors


def _shares(names: list[str]) -> dict[str, float]:
    if not names:
        return {}
    counts: dict[str, int] = defaultdict(int)
    for name in names:
        counts[name] += 1
    n = float(len(names))
    return {k: counts[k] / n for k in sorted(counts)}


def balance_labels(
    items: list[dict],
    targets: dict | None,
    seed: int,
) -> tuple[list[dict], dict]:
    """Resample each targeted family to its label shares. Size stays the same."""
    targets = targets or {}
    by_family: dict[str, list[dict]] = defaultdict(list)
    order: list[str] = []
    for item in items:
        family = str(item.get("task_family") or item.get("source") or "unknown")
        if family not in by_family:
            order.append(family)
        by_family[family].append(item)

    rng = random.Random(seed)
    kept: list[dict] = []
    report: dict[str, dict] = {}
    for family in order:
        rows = by_family[family]
        before = _shares([gold_name(it) for it in rows])
        spec = targets.get(family)
        if not spec:
            kept.extend(rows)
            report[family] = {"balanced": False, "before": before, "after": before, "n": len(rows)}
            continue
        buckets: dict[str, list[dict]] = defaultdict(list)
        for item in rows:
            buckets[gold_name(item)].append(item)
        weights = {str(k): float(v) for k, v in spec.items() if buckets.get(str(k)) and float(v) > 0}
        if not weights:
            kept.extend(rows)
            report[family] = {
                "balanced": False,
                "before": before,
                "after": before,
                "n": len(rows),
                "unused_target": sorted(spec),
            }
            continue
        quotas = _largest_remainder(len(rows), weights)
        picked: list[dict] = []
        for name, quota in quotas.items():
            pool = buckets[name]
            for _ in range(quota):
                picked.append(pool[rng.randrange(len(pool))])
        rng.shuffle(picked)
        kept.extend(picked)
        after = _shares([gold_name(it) for it in picked])
        report[family] = {"balanced": True, "before": before, "after": after, "n": len(rows)}
    return kept, report
