# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Ship / no-ship decision.

The rules file is hashed into ``rules_seal.json`` before any score exists.
``evaluate_release`` refuses to ship when the file no longer matches the seal,
when a supported question type regresses on the lockbox, when held-out
calibration error is above the cap, or when the calibrator changes an answer.
"""
from __future__ import annotations

import hashlib
import json
import os


def rules_sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def seal_rules(rules_path: str, seal_path: str) -> dict:
    """Write the seal if it is absent. A different hash later is a hard stop."""
    digest = rules_sha256(rules_path)
    if os.path.exists(seal_path):
        previous = json.load(open(seal_path, encoding="utf-8"))
        if previous.get("sha256") != digest:
            raise RuntimeError(
                "ship rules changed after they were sealed; "
                "the release would be graded on criteria it did not fix in advance"
            )
        return previous
    os.makedirs(os.path.dirname(seal_path) or ".", exist_ok=True)
    payload = {"sha256": digest, "rules_path": os.path.abspath(rules_path)}
    with open(seal_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    return payload


def _type_vetoes(candidate: dict, reference: dict, rules: dict) -> list[str]:
    margin = float(rules.get("max_type_regression", 0.02))
    support = int(rules.get("min_type_support", 50))
    vetoes = []
    for qtype, ref in (reference or {}).items():
        cur = (candidate or {}).get(qtype)
        if not cur or not ref:
            continue
        if int(ref.get("n", 0)) < support or int(cur.get("n", 0)) < support:
            continue
        drop = float(ref["accuracy"]) - float(cur["accuracy"])
        if drop > margin:
            vetoes.append(
                f"{qtype} lockbox accuracy {float(cur['accuracy']):.3f} "
                f"regresses {drop:.3f} from {float(ref['accuracy']):.3f}"
            )
    return vetoes


def evaluate_release(rules: dict, report: dict) -> dict:
    """Apply the sealed criteria. Missing lockbox scores stay pending, not a ship."""
    vetoes: list[str] = []
    if rules.get("require_rules_seal", True):
        if report.get("rules_sha256") != report.get("seal_sha256"):
            vetoes.append("rules hash does not match the seal written before scoring")
    overlap = report.get("overlap") or {}
    if rules.get("require_no_eval_overlap", True):
        for kind in ("exact", "near", "image"):
            if int(overlap.get(kind, 0)) > 0:
                vetoes.append(f"training still overlaps evaluation on {kind}")
    if rules.get("require_vision_frozen", True) and report.get("vision_frozen") is not True:
        vetoes.append("vision tower was not frozen")
    calibration = report.get("calibration")
    if calibration is None:
        status = "pending_calibration"
    else:
        status = "scored"
        if rules.get("require_heldout_calibration", True) and not calibration.get("held_out"):
            vetoes.append("calibrator was scored on the rows it was fit on")
        ece = calibration.get("ece")
        if ece is None or float(ece) > float(rules.get("max_ece", 0.05)):
            vetoes.append(f"held-out ECE {ece} exceeds {rules.get('max_ece', 0.05)}")
        if rules.get("calibrator_must_preserve_argmax", True) and not calibration.get("argmax_preserved"):
            vetoes.append("calibrator changed an argmax")
    lockbox = report.get("lockbox")
    if lockbox is None:
        status = "pending_lockbox"
    else:
        vetoes.extend(_type_vetoes(lockbox.get("by_type") or {}, report.get("reference_lockbox") or {}, rules))
        for gap in report.get("gaps") or []:
            if gap.get("gap"):
                vetoes.append("gap " + ",".join(f"{k}={v}" for k, v in sorted(gap["slice"].items())))
    ship = status == "scored" and lockbox is not None and not vetoes
    if status == "scored" and lockbox is None:
        status = "pending_lockbox"
    return {"ship": ship, "status": "ship" if ship else ("no_ship" if vetoes and status == "scored" else status), "vetoes": vetoes}
