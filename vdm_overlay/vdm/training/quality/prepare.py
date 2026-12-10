# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Build the training corpus for the lightning routine.

Order is fixed: seal the ship rules, audit, exact and near-duplicate removal
against evaluation and the lockbox, label-share balancing, then the curriculum.
The seal is written before any of those reports exist.
"""
from __future__ import annotations

import argparse
import json
import os

from vdm.data.schema import read_jsonl
from vdm.training.quality.audit import audit_items
from vdm.training.quality.balance import balance_labels
from vdm.training.quality.curriculum import build_curriculum
from vdm.training.quality.dedup import dedup_items
from vdm.training.quality.errors import QualityError
from vdm.training.quality.ship import seal_rules

_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RULES = os.path.join(_DIR, "ship_rules.json")
DEFAULT_POLICY = os.path.join(_DIR, "source_policy.json")


def _read_rules(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_many(paths: list[str] | None) -> list[dict]:
    rows: list[dict] = []
    for path in paths or []:
        rows.extend(read_jsonl(path))
    return rows


def prepare_corpus(
    items: list[dict],
    eval_items: list[dict],
    lockbox_items: list[dict],
    rules: dict,
    policy: dict,
    steps: int,
    batch_size: int,
    seed: int,
    label_targets: dict | None = None,
    replay_share: float | None = None,
) -> dict:
    kept, audit_report = audit_items(items, rules, policy)
    cleaned, dedup_report = dedup_items(kept, eval_items, lockbox_items, rules)
    considered = dedup_report["in"] - dedup_report["train_exact_dropped"]
    dropped = dedup_report["contamination_dropped"]
    fraction = (dropped / considered) if considered else 1.0
    if not cleaned:
        raise QualityError("no trainable rows after the audit and the evaluation-set dedup")
    cap = float(rules.get("max_drop_fraction", 0.5))
    if fraction > cap:
        raise QualityError(
            f"dedup removed {fraction:.1%} of the audited rows, above the {cap:.0%} cap; "
            "the training file overlaps the evaluation or lockbox set"
        )
    balanced, balance_report = balance_labels(cleaned, label_targets, seed)
    stages = build_curriculum(
        balanced,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        replay_share=replay_share,
    )
    return {
        "audit": audit_report,
        "dedup": dedup_report,
        "drop_fraction": fraction,
        "balance": balance_report,
        "stages": stages,
        "n_train": len(balanced),
    }


def write_manifest(path: str, prepared: dict, seal: dict) -> None:
    stages = []
    for stage in prepared["stages"]:
        stages.append(
            {
                "name": stage["name"],
                "steps": stage["steps"],
                "rows": len(stage["items"]),
                "report": stage["report"],
            }
        )
    payload = {
        "seal": seal,
        "audit": prepared["audit"],
        "dedup": prepared["dedup"],
        "drop_fraction": prepared["drop_fraction"],
        "balance": prepared["balance"],
        "n_train": prepared["n_train"],
        "stages": stages,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")


def main():
    ap = argparse.ArgumentParser(description="Audit, dedup and stage a lightning corpus")
    ap.add_argument("--train_items", nargs="+", required=True)
    ap.add_argument("--eval_items", nargs="*", default=[])
    ap.add_argument("--lockbox", nargs="*", default=[])
    ap.add_argument("--label_targets", default=None)
    ap.add_argument("--rules", default=DEFAULT_RULES)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay_share", type=float, default=None)
    args = ap.parse_args()
    rules = _read_rules(args.rules)
    policy = _read_rules(args.policy)
    seal = seal_rules(args.rules, os.path.join(args.out, "rules_seal.json"))
    targets = _read_rules(args.label_targets) if args.label_targets else None
    prepared = prepare_corpus(
        _read_many(args.train_items),
        _read_many(args.eval_items),
        _read_many(args.lockbox),
        rules,
        policy,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        label_targets=targets,
        replay_share=args.replay_share,
    )
    write_manifest(os.path.join(args.out, "lightning_manifest.json"), prepared, seal)
    print(json.dumps({"n_train": prepared["n_train"], "stages": [s["name"] for s in prepared["stages"]]}))


if __name__ == "__main__":
    main()
