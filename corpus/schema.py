"""Visual Jev item schema, validation, and ship-rule source guards.

Strictly matches V-JEV/code/vdm/data/schema.py and
V-JEV/code/vdm/training/quality/audit.py so every emitted row passes the
Lightning quality pipeline without silent drops.
"""
from __future__ import annotations

import hashlib
from typing import Any

# Hard-blocked sources from V-JEV/code/vdm/training/quality/ship_rules.json.
BLOCKED_SOURCES = frozenset({"textvqa", "tallyqa", "jevbench", "imagejevbench"})

ALLOWED_QTYPES = frozenset({"choice", "claim", "noul", "score", "box"})
ALLOWED_USE_CASES = frozenset(
    {"rules", "maths", "games", "everyday", "support", "safety", "coding", "finance"}
)
ALLOWED_PROVENANCE = frozenset({"human", "model_agreement", "dataset_gold"})
CLAIM_LABELS = ("supported", "contradicted", "not_determined")
K_MAX = 16


def stable_id(*parts: object) -> str:
    """Deterministic 16-hex-char identifier."""
    raw = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def assert_source_allowed(source: str, task_family: str = "") -> None:
    """Raise immediately if a held-out benchmark source is touched."""
    src = str(source or "").strip().lower()
    fam = str(task_family or "").strip().lower()
    if src in BLOCKED_SOURCES or any(fam.startswith(b) for b in BLOCKED_SOURCES):
        raise ValueError(
            f"Blocked held-out source/family rejected by ship rules: source={source!r}, family={task_family!r}"
        )


def make_item(
    *,
    source: str,
    task_family: str,
    qtype: str,
    use_case: str,
    image_path: str,
    parent_image_id: str,
    question_id: str,
    instruction: str,
    candidates: list[str] | None,
    label: int,
    license_name: str,
    shared_context: str = "",
    parent_image_path: str | None = None,
    split: str = "train",
    role: str = "train",
    label_source: str = "dataset_gold",
    intervention: str = "none",
    intervention_chain: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Construct and validate a Visual Jev decision item.

    Returns None when a candidate row fails structural validation (invalid K,
    duplicate/empty candidates, bad label, empty instruction) rather than
    emitting a row that audit.py would later reject.
    """
    assert_source_allowed(source, task_family)

    if qtype not in ALLOWED_QTYPES:
        return None
    if use_case not in ALLOWED_USE_CASES:
        return None
    if label_source not in ALLOWED_PROVENANCE:
        return None
    if not license_name or not str(license_name).strip():
        return None

    clean_instruction = " ".join(str(instruction or "").split()).strip()
    if not clean_instruction:
        return None

    clean_context = str(shared_context or "").strip()

    if qtype == "claim":
        k = len(CLAIM_LABELS)
        clean_cands = None
    else:
        if not candidates:
            return None
        clean_cands = [" ".join(str(c).split()).strip() for c in candidates]
        if any(not c for c in clean_cands):
            return None
        # Reject duplicate options (case-insensitive)
        if len({c.lower() for c in clean_cands}) != len(clean_cands):
            return None
        k = len(clean_cands)
        if not (2 <= k <= K_MAX):
            return None
        if qtype == "noul" and k != 2:
            return None

    if not isinstance(label, int) or not (0 <= label < k):
        return None

    base = stable_id(source, parent_image_id, question_id, qtype, clean_instruction)
    item_suffix = ":orig" if intervention == "none" else f":{intervention}"

    meta: dict[str, Any] = {}
    if extra_meta:
        meta.update(extra_meta)
    meta.update(
        {
            "split": split,
            "role": role,
            "license": str(license_name).strip(),
            "label_source": label_source,
            "use_case": use_case,
            "modality": "image",
            "language": str(meta.get("language") or "en"),
        }
    )

    return {
        "item_id": base + item_suffix,
        "base_id": base,
        "source": source,
        "task_family": task_family,
        "qtype": qtype,
        "image_path": image_path,
        "parent_image_path": parent_image_path or image_path,
        "parent_image_id": parent_image_id,
        "question_id": str(question_id),
        "shared_context": clean_context,
        "instruction": clean_instruction,
        "candidates": clean_cands,
        "label": label,
        "answerable": 1,
        "decision_supervised": 1,
        "intervention": intervention,
        "intervention_chain": list(intervention_chain or []),
        "meta": meta,
    }
