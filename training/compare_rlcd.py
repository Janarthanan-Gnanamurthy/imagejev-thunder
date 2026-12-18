"""Decide RLCD against its CE control with the pre-declared rule in rlcd_decision.json.

Both arms must have been scored by eval_and_calibrate.py (and eval_paper_gates.py)
with their own calibrators. The comparison is paired: the same lockbox items,
each arm's calibrated probabilities.

Per arm: accuracy, Brier, NLL, ECE, AURC and Cov@5% (the share of items that can
be decided, most confident first, at no more than 5% error; the coverage metric
of OpenJev-RLCD). Between arms: McNemar's exact test on accuracy, and a paired
bootstrap 95% interval for the Brier, accuracy and coverage differences.

    python training/compare_rlcd.py \\
        --control   /content/drive/MyDrive/imagejev-thunder/runs/rlcd_pilot_ce \\
        --candidate /content/drive/MyDrive/imagejev-thunder/runs/rlcd_pilot_rlcd --candidate-tag reason \\
        --vdm-code /content/Visual-Jev/code
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_RULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlcd_decision.json")


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _suffix(tag: str) -> str:
    return f"_{tag}" if tag else ""


def load_arm(run_dir: str, tag: str, split: str) -> dict[str, Any]:
    sfx = _suffix(tag)
    preds = os.path.join(run_dir, f"eval{sfx}", f"{split}_preds.jsonl")
    calib = os.path.join(run_dir, f"calibrator{sfx}.json")
    for path in (preds, calib):
        if not os.path.isfile(path):
            raise SystemExit(f"missing {path}: run eval_and_calibrate.py (with --out-tag {tag!r}) first")
    latest: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(preds):
        if r.get("model") == "trained" and not r.get("error"):
            latest[r["item_id"]] = r          # append-only file: the last row per item wins
    arm = {"rows": latest, "head": json.load(open(calib, encoding="utf-8")), "run_dir": run_dir, "tag": tag}
    for name, key in ((f"paper_gates{sfx}.json", "gates"), (f"eval_summary{sfx}.json", "summary")):
        path = os.path.join(run_dir, name)
        arm[key] = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else None
    return arm


def calibrated(arm: dict[str, Any], ids: list[str], probabilities_fn, rules: dict[str, Any],
               use_calibrator: bool) -> list[np.ndarray]:
    out = []
    for i in ids:
        r = arm["rows"][i]
        if use_calibrator:
            rec = {"qtype": r["qtype"], "logits": r["lm_option_logits"], "label": r["label"],
                   "modality": r.get("modality", "image")}
            if r.get("features") is not None:
                rec["features"] = r["features"]
            p = np.asarray(probabilities_fn(rec, arm["head"], rules), dtype=np.float64)
        else:
            z = np.asarray(r["lm_option_logits"], dtype=np.float64)
            p = np.exp(z - z.max())
            p /= p.sum()
        out.append(p)
    return out


def per_item(probs: list[np.ndarray], labels: np.ndarray) -> dict[str, np.ndarray]:
    conf = np.asarray([p.max() for p in probs])
    correct = np.asarray([float(int(p.argmax()) == int(y)) for p, y in zip(probs, labels)])
    brier = np.asarray([float(((p - np.eye(len(p))[int(y)]) ** 2).sum()) for p, y in zip(probs, labels)])
    nll = np.asarray([-math.log(max(float(p[int(y)]), 1e-12)) for p, y in zip(probs, labels)])
    return {"conf": conf, "correct": correct, "brier": brier, "nll": nll}


def coverage_at(conf: np.ndarray, correct: np.ndarray, max_error: float) -> float:
    """Largest share of items, taken most confident first, whose error rate is <= max_error."""
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(1.0 - correct[order]) / np.arange(1, len(order) + 1)
    ok = np.nonzero(err <= max_error + 1e-12)[0]
    return float((ok[-1] + 1) / len(order)) if len(ok) else 0.0


def aurc(conf: np.ndarray, correct: np.ndarray) -> float:
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(1.0 - correct[order]) / np.arange(1, len(order) + 1)
    return float(err.mean())


def mcnemar_exact(control_correct: np.ndarray, cand_correct: np.ndarray) -> tuple[int, int, float]:
    """(control right & candidate wrong, control wrong & candidate right, two-sided exact p)."""
    b = int(((control_correct == 1) & (cand_correct == 0)).sum())
    c = int(((control_correct == 0) & (cand_correct == 1)).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return b, c, min(1.0, 2.0 * tail)


def summarize(m: dict[str, np.ndarray], max_error: float, ece_fn, bins: int) -> dict[str, float]:
    return {
        "accuracy": float(m["correct"].mean()),
        "brier": float(m["brier"].mean()),
        "nll": float(m["nll"].mean()),
        "ece": float(ece_fn(m["conf"], m["correct"], bins)),
        "aurc": aurc(m["conf"], m["correct"]),
        "cov": coverage_at(m["conf"], m["correct"], max_error),
    }


def bootstrap(ctrl: dict[str, np.ndarray], cand: dict[str, np.ndarray], max_error: float,
              resamples: int, seed: int) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(ctrl["correct"])
    d = {"accuracy": [], "brier": [], "cov": []}
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        d["accuracy"].append(cand["correct"][idx].mean() - ctrl["correct"][idx].mean())
        d["brier"].append(cand["brier"][idx].mean() - ctrl["brier"][idx].mean())
        d["cov"].append(coverage_at(cand["conf"][idx], cand["correct"][idx], max_error)
                        - coverage_at(ctrl["conf"][idx], ctrl["correct"][idx], max_error))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in d.items()}


def gate_drops(ctrl_gates: dict | None, cand_gates: dict | None) -> dict[str, float] | None:
    if not ctrl_gates or not cand_gates:
        return None
    a, b = ctrl_gates.get("benchmarks") or {}, cand_gates.get("benchmarks") or {}
    return {k: round(b[k]["accuracy"] - a[k]["accuracy"], 4) for k in sorted(set(a) & set(b))}


def decide(rules: dict[str, Any], delta: dict[str, float], ci: dict[str, tuple[float, float]],
           mcnemar: tuple[int, int, float], drops: dict[str, float] | None) -> dict[str, Any]:
    req = rules["adopt_if_all"]
    b, c, p = mcnemar
    checks = {
        "brier_better": ci["brier"][1] < float(req["brier_delta_ci95_upper_below"]),
        "coverage_gain": delta["cov"] >= float(req["cov_gain_at_least"]),
        "accuracy_not_worse": not (c < b and p < float(req["accuracy_not_significantly_worse_p"])),
        "paper_benchmarks_held": (drops is not None
                                  and min(drops.values(), default=0.0) >= -float(req["paper_benchmark_max_accuracy_drop"])),
    }
    return {"adopt": all(checks.values()), "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--control", required=True, help="run dir of the CE direct-scorer arm")
    ap.add_argument("--control-tag", default="")
    ap.add_argument("--candidate", required=True, help="run dir of the RLCD arm")
    ap.add_argument("--candidate-tag", default="reason")
    ap.add_argument("--rules", default=DEFAULT_RULES)
    ap.add_argument("--vdm-code", default="/content/Visual-Jev/code")
    ap.add_argument("--out", default=None, help="decision json (default: <candidate>/rlcd_decision_<tag>.json)")
    args = ap.parse_args()

    from training import apply_vdm_overlay

    apply_vdm_overlay(args.vdm_code)
    if args.vdm_code not in sys.path:
        sys.path.insert(0, args.vdm_code)
    from vdm.training.quality.calibrate import expected_calibration_error, probabilities
    from vdm.training.quality.prepare import DEFAULT_RULES as SHIP_RULES

    rules = json.load(open(args.rules, encoding="utf-8"))
    rules_sha = hashlib.sha256(open(args.rules, "rb").read()).hexdigest()
    ship_rules = json.load(open(SHIP_RULES, encoding="utf-8"))
    bins = int(ship_rules.get("ece_bins", 10))
    max_error = float(rules["cov_max_error"])

    ctrl = load_arm(args.control, args.control_tag, rules["split"])
    cand = load_arm(args.candidate, args.candidate_tag, rules["split"])
    ids = sorted(set(ctrl["rows"]) & set(cand["rows"]))
    if not ids:
        raise SystemExit("the two arms share no scored items")
    only = len(set(ctrl["rows"]) ^ set(cand["rows"]))
    clash = [i for i in ids if (int(ctrl["rows"][i]["label"]), int(ctrl["rows"][i]["k"]))
             != (int(cand["rows"][i]["label"]), int(cand["rows"][i]["k"]))]
    if clash:
        raise SystemExit(f"the arms disagree on label or option count for {len(clash)} items "
                         f"(e.g. {clash[0]}): they were not scored on the same {rules['split']}")
    labels = np.asarray([int(ctrl["rows"][i]["label"]) for i in ids])

    m_ctrl = per_item(calibrated(ctrl, ids, probabilities, ship_rules, rules["calibrated"]), labels)
    m_cand = per_item(calibrated(cand, ids, probabilities, ship_rules, rules["calibrated"]), labels)
    s_ctrl = summarize(m_ctrl, max_error, expected_calibration_error, bins)
    s_cand = summarize(m_cand, max_error, expected_calibration_error, bins)
    delta = {k: s_cand[k] - s_ctrl[k] for k in s_ctrl}
    ci = bootstrap(m_ctrl, m_cand, max_error, int(rules["bootstrap_resamples"]), int(rules["bootstrap_seed"]))
    mc = mcnemar_exact(m_ctrl["correct"], m_cand["correct"])
    drops = gate_drops(ctrl["gates"], cand["gates"])
    verdict = decide(rules, delta, ci, mc, drops)

    cov_name = f"cov@{max_error:.0%}"
    print(f"rules {args.rules} sha256={rules_sha[:16]}")
    print(f"{rules['split']}: {len(ids):,} paired items" + (f" ({only} scored by one arm only, ignored)" if only else ""))
    print(f"{'':<10}{'accuracy':>10}{'brier':>9}{'nll':>9}{'ece':>8}{'aurc':>8}{cov_name:>9}")
    for name, s in (("CE", s_ctrl), ("RLCD", s_cand)):
        print(f"{name:<10}{s['accuracy']:>10.4f}{s['brier']:>9.4f}{s['nll']:>9.4f}{s['ece']:>8.4f}{s['aurc']:>8.4f}{s['cov']:>9.4f}")
    print(f"{'delta':<10}{delta['accuracy']:>+10.4f}{delta['brier']:>+9.4f}{delta['nll']:>+9.4f}"
          f"{delta['ece']:>+8.4f}{delta['aurc']:>+8.4f}{delta['cov']:>+9.4f}")
    print(f"95% CI    accuracy [{ci['accuracy'][0]:+.4f}, {ci['accuracy'][1]:+.4f}]  "
          f"brier [{ci['brier'][0]:+.4f}, {ci['brier'][1]:+.4f}]  {cov_name} [{ci['cov'][0]:+.4f}, {ci['cov'][1]:+.4f}]")
    print(f"McNemar   CE-only right {mc[0]}, RLCD-only right {mc[1]}, p = {mc[2]:.4g}")
    print(f"paper benchmarks (RLCD - CE accuracy): {drops if drops is not None else 'missing paper_gates json'}")
    for name, arm in (("CE", ctrl), ("RLCD", cand)):
        st = (arm["summary"] or {}).get("rationale_stats")
        if st:
            print(f"{name} rationale stats: {st}")
    print("checks:", verdict["checks"])
    print("ADOPT RLCD" if verdict["adopt"] else "KEEP CE + TEMPERATURE")

    out = args.out or os.path.join(args.candidate, f"rlcd_decision{_suffix(args.candidate_tag)}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"rules_file": args.rules, "rules_sha256": rules_sha, "n": len(ids),
                   "control": {"run_dir": args.control, "tag": args.control_tag, **s_ctrl},
                   "candidate": {"run_dir": args.candidate, "tag": args.candidate_tag, **s_cand},
                   "delta": delta, "ci95": ci, "mcnemar": {"ce_only": mc[0], "rlcd_only": mc[1], "p": mc[2]},
                   "paper_benchmark_deltas": drops, **verdict}, fh, indent=2)
        fh.write("\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
