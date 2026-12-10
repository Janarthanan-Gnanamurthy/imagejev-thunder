# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Data-quality gate.

A row is trainable only when its licence is known, its label came from a
person, the source dataset's own gold, or agreement of at least two models,
and it is not a held-out evaluation item. Flawed rows are dropped and counted.
They are not repaired in place.
"""
from __future__ import annotations

from vdm.data.schema import CLAIM_LABELS, K_MAX

ALLOWED_QTYPES = ("choice", "claim", "noul", "score", "box")


def _meta(item: dict) -> dict:
    meta = item.get("meta") or {}
    return meta if isinstance(meta, dict) else {}


def image_key(item: dict) -> str:
    meta = _meta(item)
    for value in (
        item.get("parent_image_id"),
        meta.get("parent_image_id"),
        meta.get("image_id"),
    ):
        if value:
            return str(value)
    path = item.get("parent_image_path") or item.get("image_path") or ""
    return str(path)


def resolve_license(item: dict, policy: dict) -> str | None:
    meta = _meta(item)
    if meta.get("license"):
        return str(meta["license"])
    return (policy.get("licenses") or {}).get(item.get("source"))


def resolve_provenance(item: dict, policy: dict) -> str | None:
    meta = _meta(item)
    if meta.get("label_source"):
        return str(meta["label_source"])
    if item.get("source") in set(policy.get("gold_sources") or []):
        return str(policy.get("provenance_default") or "dataset_gold")
    return None


def provenance_ok(item: dict, provenance: str | None, policy: dict) -> bool:
    allowed = set(policy.get("allowed_provenance") or [])
    if provenance not in allowed:
        return False
    if provenance != "model_agreement":
        return True
    meta = _meta(item)
    models = meta.get("agreement_models") or []
    n_models = meta.get("n_models", len(models) if isinstance(models, list) else 0)
    try:
        return int(n_models) >= 2
    except (TypeError, ValueError):
        return False


def candidate_count(item: dict) -> int:
    if item.get("qtype") == "claim":
        return len(CLAIM_LABELS)
    cands = item.get("candidates") or []
    return len(cands)


def audit_reason(item: dict, rules: dict, policy: dict) -> str | None:
    """Return a short drop reason, or None when the row may be trained on."""
    qtype = item.get("qtype")
    if qtype not in ALLOWED_QTYPES:
        return "qtype"
    source = str(item.get("source") or "")
    family = str(item.get("task_family") or "")
    blocked = set(rules.get("block_sources") or [])
    if source in blocked or any(family.startswith(name) for name in blocked):
        return "held_out_source"
    meta = _meta(item)
    role = str(meta.get("role") or "")
    if role in set(rules.get("block_roles") or []):
        return "held_out_role"
    split = str(meta.get("split") or item.get("split") or "")
    if split in set(rules.get("block_splits") or []):
        return "held_out_split"
    if not item.get("decision_supervised", 1):
        return "unsupervised"
    label = item.get("label")
    k = candidate_count(item)
    if k < 2 or k > K_MAX:
        return "option_count"
    if not isinstance(label, int) or not 0 <= label < k:
        return "label"
    if qtype == "noul" and k != 2:
        return "noul_width"
    if qtype != "claim" and not item.get("candidates"):
        return "candidates"
    if not str(item.get("instruction") or "").strip():
        return "instruction"
    provenance = resolve_provenance(item, policy)
    if not provenance_ok(item, provenance, policy):
        return "provenance"
    if not resolve_license(item, policy):
        return "license"
    return None


def audit_items(items: list[dict], rules: dict, policy: dict) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    reasons: dict[str, int] = {}
    for item in items:
        reason = audit_reason(item, rules, policy)
        if reason is None:
            kept.append(item)
        else:
            reasons[reason] = reasons.get(reason, 0) + 1
    report = {
        "in": len(items),
        "kept": len(kept),
        "dropped": len(items) - len(kept),
        "reasons": reasons,
    }
    return kept, report
