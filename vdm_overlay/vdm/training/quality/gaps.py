# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Gap hunting.

Compare a candidate with another system by use case, language and question
type. A slice is a gap when the candidate trails by more than the ship-rule
margin on enough items. The report names the slice. It does not invent rows
to fill it; new training rows have to come in through the same audit.
"""
from __future__ import annotations

from collections import defaultdict


def _slice_key(row: dict, fields: tuple[str, ...]) -> tuple:
    return tuple(str(row.get(field) or "unknown") for field in fields)


def _accuracy(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return float(sum(1 for row in rows if row.get("correct")) / len(rows))


def gap_report(
    candidate: list[dict],
    reference: list[dict] | None = None,
    fields: tuple[str, ...] = ("use_case", "language", "qtype"),
    margin: float = 0.02,
    min_support: int = 50,
) -> dict:
    cand: dict[tuple, list[dict]] = defaultdict(list)
    for row in candidate:
        cand[_slice_key(row, fields)].append(row)
    ref: dict[tuple, list[dict]] = defaultdict(list)
    for row in reference or []:
        ref[_slice_key(row, fields)].append(row)

    slices = []
    gaps = []
    keys = sorted(set(cand) | set(ref))
    for key in keys:
        c_rows = cand.get(key, [])
        r_rows = ref.get(key, [])
        c_acc = _accuracy(c_rows)
        r_acc = _accuracy(r_rows)
        entry = {
            "slice": dict(zip(fields, key)),
            "n": len(c_rows),
            "accuracy": c_acc,
            "reference_n": len(r_rows),
            "reference_accuracy": r_acc,
        }
        if (
            reference is not None
            and c_acc is not None
            and r_acc is not None
            and len(c_rows) >= min_support
            and len(r_rows) >= min_support
            and r_acc - c_acc > margin
        ):
            entry["gap"] = True
            gaps.append(entry)
        else:
            entry["gap"] = False
        slices.append(entry)
    return {"fields": list(fields), "slices": slices, "gaps": gaps}
