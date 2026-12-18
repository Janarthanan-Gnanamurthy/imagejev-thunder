"""Phase 2 + Phase 3 evaluation & post-hoc calibration for imagejev-thunder.

What this script does:
1. Scores `calib.jsonl` and `lockbox.jsonl` (grouped by `(image_path, shared_context)`
   so multi-question prefix sharing never mixes distinct contexts!).
2. Evaluates both the untouched base `Qwen3-VL-4B-Instruct` AND the trained LoRA
   (resumable JSONL predictions written to Drive so Colab disconnects lose nothing).
3. Fits the calibrator on `calib.jsonl` using
   `vdm.training.quality.calibrate.fit_calibrator` (never touching `lockbox`):
   per-(qtype, K) temperatures with pooled fallbacks, plus a residual head that
   reads the readout residual at layers 10/16/21/26 (captured during scoring,
   compressed to 132 numbers per row). The head ships only if it beats plain
   temperatures on held-out calib NLL. `--no-residual` skips the capture.
4. Verifies ship gates on `lockbox.jsonl`:
   - 100% argmax preservation after calibration
   - Calibrated ECE <= 0.05
   - Accuracy & calibration breakdown by `qtype`, `use_case`, and `source`
5. Saves `calibrator.json` and `eval_summary.json` into `--run-dir` on Drive.

Example usage on Colab L4:

    python /content/imagejev-thunder/training/eval_and_calibrate.py \\
        --run-dir /content/drive/MyDrive/imagejev-thunder/runs/thunder_v1 \\
        --local-corpus /content/corpus_local \\
        --vdm-code /content/Visual-Jev/code
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training import apply_vdm_overlay


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _brier_score(probs: np.ndarray, label: int) -> float:
    one_hot = np.zeros_like(probs, dtype=np.float64)
    one_hot[int(label)] = 1.0
    return float(np.sum((probs - one_hot) ** 2))


def _score_split(
    model,
    split_name: str,
    items: list[dict[str, Any]],
    out_jsonl: str,
    *,
    score_base: bool,
    max_items: int = 0,
    feature_fn=None,
    feature_version: int | None = None,
    prep_kw: dict[str, Any] | None = None,
    rationales: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Score ``items`` and append prediction rows to ``out_jsonl`` (resumable).

    With ``feature_fn`` set, trained rows also carry calibrator ``features``
    (``feature_fn(out)`` -> ``[N, d]``) tagged ``feat_v``; cached trained rows
    without matching features are scored again. With ``rationales`` (RLCD
    mode) each question is read after its own rationale; ``prep_kw`` carries
    ``reason``/``opener`` to ``prepare_group``.
    """
    if max_items > 0:
        items = items[:max_items]

    # The file is append-only and a re-scored row is appended after the stale
    # one, so the last row per key wins.
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    stale: set[tuple[str, str]] = set()
    if os.path.isfile(out_jsonl):
        for r in _read_jsonl(out_jsonl):
            if r.get("error"):
                continue
            key = (r["model"], r["item_id"])
            if feature_fn is not None and r["model"] == "trained" and r.get("feat_v") != feature_version:
                stale.add(key)
                continue
            latest[key] = r
    stale -= latest.keys()
    seen: set[tuple[str, str]] = set(latest)
    existing: list[dict[str, Any]] = list(latest.values())
    if stale:
        print(f"[EVAL:{split_name}] re-scoring {len(stale):,} cached trained rows that lack residual features", flush=True)

    # Group by (image_path, shared_context) so prefix sharing never merges different contexts
    groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        key = (str(it["image_path"]), str(it.get("shared_context") or ""))
        groups[key].append(it)

    tags = ("base", "trained") if score_base else ("trained",)
    print(
        f"[EVAL:{split_name}] {len(items):,} items across {len(groups):,} (image, context) groups "
        f"(already cached: {len(seen):,})",
        flush=True,
    )

    def _run_group(group):
        return model.run_group(group)

    t0 = time.time()
    os.makedirs(os.path.dirname(out_jsonl) or ".", exist_ok=True)
    with open(out_jsonl, "a", encoding="utf-8") as fh:
        for g_idx, ((image_path, shared_ctx), rows) in enumerate(groups.items(), start=1):
            need = {tag: any((tag, it["item_id"]) not in seen for it in rows) for tag in tags}
            if not any(need.values()):
                continue
            questions = [
                {
                    "qtype": it["qtype"],
                    "instruction": it["instruction"],
                    "candidates": it.get("candidates"),
                    **({"rationale": rationales.get(it["item_id"], "")} if rationales is not None else {}),
                }
                for it in rows
            ]
            with Image.open(image_path) as im:
                image = im.convert("RGB")

            with torch.inference_mode():
                group = model.prepare_group(image, questions, shared_context=shared_ctx, **(prep_kw or {}))
                outputs = {}
                if need.get("base"):
                    with model.backbone.disable_adapter():
                        outputs["base"] = _run_group(group)
                if need.get("trained"):
                    outputs["trained"] = _run_group(group)

            for tag, out in outputs.items():
                feats = feature_fn(out) if (feature_fn is not None and tag == "trained") else None
                for i, it in enumerate(rows):
                    rec_key = (tag, it["item_id"])
                    if rec_key in seen:
                        continue
                    k = int(group.n_options[i])
                    logits = [round(float(x), 6) for x in out["lm_option_logits"][i, :k].float().tolist()]
                    probs = torch.softmax(torch.tensor(logits, dtype=torch.float64), dim=-1).numpy()
                    pick = int(np.argmax(probs))
                    meta = it.get("meta") or {}
                    rec = {
                        "model": tag,
                        "split": split_name,
                        "item_id": it["item_id"],
                        "parent_image_id": it.get("parent_image_id") or it["item_id"],
                        "source": it.get("source"),
                        "qtype": it.get("qtype") or "choice",
                        "use_case": meta.get("use_case") or "unknown",
                        "modality": meta.get("modality") or "image",
                        "k": k,
                        "label": int(it["label"]),
                        "pred": pick,
                        "correct": bool(pick == int(it["label"])),
                        "confidence": round(float(probs[pick]), 6),
                        "lm_option_logits": logits,
                    }
                    if feats is not None:
                        rec["features"] = [round(float(v), 5) for v in feats[i]]
                        rec["feat_v"] = feature_version
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    existing.append(rec)
                    seen.add(rec_key)

            if g_idx % 50 == 0:
                fh.flush()
                print(
                    f"  [{split_name}] {g_idx:,}/{len(groups):,} groups ({time.time() - t0:.0f}s)",
                    flush=True,
                )
        fh.flush()
    # The cache can hold rows of another corpus's split (a run dir re-scored on
    # corpus_v3); only this split's items count.
    wanted = {it["item_id"] for it in items}
    return [r for r in existing if r["item_id"] in wanted]


def _summarize_metrics(
    rows: list[dict[str, Any]],
    *,
    calibrator_head: dict[str, Any] | None,
    rules: dict[str, Any],
    probabilities_fn,
    ece_fn,
) -> dict[str, Any]:
    if not rows:
        return {"n": 0}

    def _eval_subset(subset: list[dict[str, Any]]) -> dict[str, Any]:
        confs, corr, briers, nlls = [], [], [], []
        for r in subset:
            rec = {
                "qtype": r["qtype"],
                "logits": r["lm_option_logits"],
                "label": r["label"],
                "modality": r.get("modality", "image"),
            }
            if r.get("features") is not None:
                rec["features"] = r["features"]
            if calibrator_head is not None:
                p = probabilities_fn(rec, calibrator_head, rules)
            else:
                z = np.asarray(r["lm_option_logits"], dtype=np.float64)
                z = z - np.max(z)
                e = np.exp(z)
                p = e / np.sum(e)
            top = int(np.argmax(p))
            lbl = int(r["label"])
            confs.append(float(p[top]))
            corr.append(1.0 if top == lbl else 0.0)
            briers.append(_brier_score(p, lbl))
            nlls.append(-math.log(max(float(p[lbl]), 1e-12)))
        return {
            "n": len(subset),
            "accuracy": round(float(np.mean(corr)), 4),
            "ece": round(float(ece_fn(np.asarray(confs), np.asarray(corr), int(rules.get("ece_bins", 10)))), 4),
            "brier": round(float(np.mean(briers)), 4),
            "nll": round(float(np.mean(nlls)), 4),
        }

    by_qtype: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_use: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_qtype[str(r["qtype"])].append(r)
        by_use[str(r.get("use_case") or "unknown")].append(r)
        by_source[str(r.get("source") or "unknown")].append(r)

    return {
        "overall": _eval_subset(rows),
        "by_qtype": {k: _eval_subset(v) for k, v in sorted(by_qtype.items())},
        "by_use_case": {k: _eval_subset(v) for k, v in sorted(by_use.items())},
        "by_source": {k: _eval_subset(v) for k, v in sorted(by_source.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained LoRA on lockbox and fit held-out calibrator.")
    ap.add_argument("--run-dir", required=True, help="Trained run directory on Drive (contains lora/).")
    ap.add_argument("--lora-subdir", default="lora", help="Subdirectory under --run-dir containing LoRA weights (e.g. lora or step_3000/lora).")
    ap.add_argument("--local-corpus", default="/content/corpus_local", help="Staged local corpus dir with calib.jsonl & lockbox.jsonl.")
    ap.add_argument("--vdm-code", default="/content/Visual-Jev/code", help="Path to Visual-Jev/code.")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=401408)
    ap.add_argument("--skip-base", action="store_true", help="Only evaluate the trained LoRA (2x faster).")
    ap.add_argument("--max-calib", type=int, default=0, help="Optional cap on calib items (0 = all).")
    ap.add_argument("--max-lockbox", type=int, default=0, help="Optional cap on lockbox items (0 = all).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--no-residual",
        action="store_true",
        help="Do not capture readout residuals; the calibrator then uses logit statistics and temperatures only.",
    )
    ap.add_argument(
        "--out-tag",
        default="",
        help="Write to eval_<tag>/, calibrator_<tag>.json and eval_summary_<tag>.json so a probe run "
        "(e.g. another --max-pixels) neither reuses nor overwrites the main eval.",
    )
    ap.add_argument(
        "--read-mode",
        choices=("causal", "bidirectional"),
        default="causal",
        help="How the model reads each prompt. bidirectional = two-way through the full-attention "
        "layers, the H2O-Lightning default for a model trained with two-way steps.",
    )
    ap.add_argument(
        "--rationale",
        choices=("off", "greedy", "sample"),
        default="off",
        help="RLCD read: the model writes one rationale per question (greedy or sampled at T=1), then "
        "the option letters are read after it. Rationales are cached in eval_<tag>/rationales_<split>.jsonl.",
    )
    ap.add_argument("--rationale-max-tokens", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=32, help="Questions per generate() call in rationale mode.")
    args = ap.parse_args()
    suffix = f"_{args.out_tag}" if args.out_tag else ""

    # Cached predictions record neither resolution, read mode nor rationale mode: refuse to mix them.
    prior_summary = os.path.join(args.run_dir, f"eval_summary{suffix}.json")
    if os.path.isfile(prior_summary):
        prior = json.load(open(prior_summary, encoding="utf-8"))
        prior_px = prior.get("max_pixels")
        prior_mode = prior.get("read_mode", "causal")
        prior_rat = prior.get("rationale", "off")
        if ((prior_px is not None and int(prior_px) != args.max_pixels) or prior_mode != args.read_mode
                or prior_rat != args.rationale):
            raise SystemExit(
                f"{prior_summary} was scored at max_pixels={prior_px}, read_mode={prior_mode}, rationale={prior_rat}; "
                f"this run asks for {args.max_pixels}, {args.read_mode}, {args.rationale}. "
                "Pass --out-tag so cached rows are not mixed."
            )
    if args.rationale != "off" and args.read_mode != "causal":
        raise SystemExit("--rationale reads after a generated rationale, which is one-way: use --read-mode causal")
    if args.rationale != "off" and not args.skip_base:
        print("[RATIONALE] base rows are not scored in rationale mode (they would read the adapter's "
              "rationales); score the run's step_0 adapter for a base-with-rationale number", flush=True)
        args.skip_base = True

    apply_vdm_overlay(args.vdm_code)
    sys.path.insert(0, args.vdm_code)
    from peft import PeftModel
    from vdm.models.vdm_model import VDM
    from vdm.training.quality.calibrate import (
        FEATURE_VERSION,
        RESIDUAL_LAYERS,
        compress_residual,
        expected_calibration_error,
        fit_calibrator,
        preserves_argmax,
        probabilities,
        records_from_predictions,
    )
    from vdm.training.quality.prepare import DEFAULT_RULES

    rules = json.load(open(DEFAULT_RULES, encoding="utf-8"))

    lora_dir = os.path.join(args.run_dir, args.lora_subdir)
    if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
        raise SystemExit(f"LoRA adapter_config.json not found at {lora_dir}")

    calib_path = os.path.join(args.local_corpus, "calib.jsonl")
    lockbox_path = os.path.join(args.local_corpus, "lockbox.jsonl")
    if not os.path.isfile(calib_path) or not os.path.isfile(lockbox_path):
        raise SystemExit(f"Missing calib.jsonl or lockbox.jsonl under {args.local_corpus}. Run stage_from_drive.py first.")

    calib_items = _read_jsonl(calib_path)
    lockbox_items = _read_jsonl(lockbox_path)

    print(f"[LOAD] Loading {args.model} + LoRA from {lora_dir} ...", flush=True)
    model = VDM(args.model, device="cuda", dtype=torch.bfloat16)
    model.processor.image_processor.max_pixels = args.max_pixels
    model.backbone = PeftModel.from_pretrained(model.backbone, lora_dir).eval()
    model.backbone.to(device="cuda", dtype=torch.bfloat16)

    model.read_mode = args.read_mode
    print(f"[LOAD] read mode: {args.read_mode}", flush=True)

    feature_fn = None
    if not args.no_residual:
        layers = tuple(int(i) for i in (rules.get("residual_layers") or RESIDUAL_LAYERS))
        model.capture_layers = layers

        def feature_fn(out):
            return compress_residual(out["residual"].float().cpu().numpy(), len(layers))

        print(f"[CALIB] Capturing readout residuals at layers {list(layers)}", flush=True)

    eval_dir = os.path.join(args.run_dir, f"eval{suffix}")
    os.makedirs(eval_dir, exist_ok=True)
    calib_preds_path = os.path.join(eval_dir, "calib_preds.jsonl")
    lockbox_preds_path = os.path.join(eval_dir, "lockbox_preds.jsonl")

    prep_kw: dict[str, Any] = {}
    rationale_stats: dict[str, Any] = {}

    def _rationales(split: str, items: list[dict[str, Any]], cap: int):
        if args.rationale == "off":
            return None
        from vdm.training.rlcd import fill_rationales

        chosen = items[:cap] if cap > 0 else items
        got, stats = fill_rationales(
            model, chosen, os.path.join(eval_dir, f"rationales_{split}.jsonl"), tag=lora_dir,
            decode=args.rationale, max_new_tokens=args.rationale_max_tokens,
            opener=prep_kw["opener"], batch_size=args.gen_batch,
        )
        rationale_stats[split] = stats
        print(f"[RATIONALE] {split}: {stats}", flush=True)
        return got

    if args.rationale != "off":
        from vdm.training.rlcd import native_opener

        prep_kw = {"reason": True, "opener": native_opener(model.processor)}
        print(f"[RATIONALE] {args.rationale}, <= {args.rationale_max_tokens} tokens, opener={prep_kw['opener']!r}", flush=True)

    # 1. Score calibration split (trained LoRA only — base doesn't need calibration)
    calib_rows = _score_split(
        model, "calib", calib_items, calib_preds_path, score_base=False, max_items=args.max_calib,
        feature_fn=feature_fn, feature_version=FEATURE_VERSION,
        prep_kw=prep_kw, rationales=_rationales("calib", calib_items, args.max_calib),
    )
    trained_calib = [r for r in calib_rows if r["model"] == "trained"]

    # 2. Fit the calibrator (temperatures + residual head) on calib split ONLY
    calib_records = records_from_predictions(trained_calib)
    fitted = fit_calibrator(calib_records, rules, seed=args.seed)
    head = fitted["head"]
    calib_out = os.path.join(args.run_dir, f"calibrator{suffix}.json")
    with open(calib_out, "w", encoding="utf-8") as fh:
        json.dump(head, fh, indent=2)
        fh.write("\n")
    print(f"[CALIB] Saved calibrator -> {calib_out}", flush=True)
    for name, cand in fitted.get("candidates", {}).items():
        print(
            f"[CALIB] held-out {name:<11}: ece={cand['ece']:.4f} nll={cand['nll']:.4f} "
            f"argmax_preserved={cand['argmax_preserved']}",
            flush=True,
        )
    print(f"[CALIB] Selected: {head.get('kind')} | internal held-out calib check: {fitted['measured']}", flush=True)
    print(f"[CALIB] Per-type temperatures: {head.get('per_type')}", flush=True)
    print(
        f"[CALIB] Fallback temperatures: per_qtype={head.get('per_qtype')} global={head.get('global_temperature')}",
        flush=True,
    )

    # 3. Score held-out lockbox (both base and trained unless --skip-base)
    lockbox_rows = _score_split(
        model,
        "lockbox",
        lockbox_items,
        lockbox_preds_path,
        score_base=not args.skip_base,
        max_items=args.max_lockbox,
        feature_fn=feature_fn,
        feature_version=FEATURE_VERSION,
        prep_kw=prep_kw,
        rationales=_rationales("lockbox", lockbox_items, args.max_lockbox),
    )
    base_lb = [r for r in lockbox_rows if r["model"] == "base"]
    trained_lb = [r for r in lockbox_rows if r["model"] == "trained"]

    trained_lb_records = records_from_predictions(trained_lb)
    argmax_ok = preserves_argmax(trained_lb_records, head, rules)

    summary = {
        "lora_dir": lora_dir,
        "max_pixels": args.max_pixels,
        "read_mode": args.read_mode,
        "rationale": args.rationale,
        "rationale_stats": rationale_stats or None,
        "calibrator_file": calib_out,
        "calib_internal": fitted["measured"],
        "calibrator_kind": head.get("kind"),
        "calib_candidates": fitted.get("candidates"),
        "per_type_temperatures": head.get("per_type"),
        "fallback_temperatures": {"per_qtype": head.get("per_qtype"), "global": head.get("global_temperature")},
        "lockbox_argmax_preserved": argmax_ok,
        "lockbox_base": _summarize_metrics(
            base_lb, calibrator_head=None, rules=rules, probabilities_fn=probabilities, ece_fn=expected_calibration_error
        )
        if base_lb
        else None,
        "lockbox_trained_raw": _summarize_metrics(
            trained_lb, calibrator_head=None, rules=rules, probabilities_fn=probabilities, ece_fn=expected_calibration_error
        ),
        "lockbox_trained_calibrated": _summarize_metrics(
            trained_lb, calibrator_head=head, rules=rules, probabilities_fn=probabilities, ece_fn=expected_calibration_error
        ),
    }

    # Data v3 keeps corpus_v2's lockbox verbatim inside its own (lockbox_frozen.jsonl).
    # Report that part separately: it is the number comparable with v1, v2 and the
    # RLCD pilot. The rest is the new sources (claims, GQA, counting, new families).
    frozen_path = os.path.join(args.local_corpus, "lockbox_frozen.jsonl")
    if os.path.isfile(frozen_path):
        frozen_ids = {json.loads(l)["item_id"] for l in open(frozen_path, encoding="utf-8") if l.strip()}
        for part, keep in (("frozen", True), ("new", False)):
            rows_p = [r for r in trained_lb if (r["item_id"] in frozen_ids) == keep]
            if rows_p:
                summary[f"lockbox_{part}_trained_calibrated"] = _summarize_metrics(
                    rows_p, calibrator_head=head, rules=rules, probabilities_fn=probabilities,
                    ece_fn=expected_calibration_error,
                )

    max_ece = float(rules.get("max_ece", 0.05))
    cal_ece = summary["lockbox_trained_calibrated"]["overall"]["ece"]
    summary["ece_gate_passed"] = bool(argmax_ok and cal_ece <= max_ece)

    summary_path = prior_summary
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("\n=== LOCKBOX SUMMARY ===", flush=True)
    if summary["lockbox_base"]:
        print("Base (raw)         :", summary["lockbox_base"]["overall"], flush=True)
    print("Trained (raw)      :", summary["lockbox_trained_raw"]["overall"], flush=True)
    print("Trained (calibrated):", summary["lockbox_trained_calibrated"]["overall"], flush=True)
    print(f"Argmax preserved   : {argmax_ok} | ECE <= {max_ece}: {summary['ece_gate_passed']}", flush=True)
    if "lockbox_frozen_trained_calibrated" in summary:
        print("Frozen v2 part (cal):", summary["lockbox_frozen_trained_calibrated"]["overall"],
              "<- compare with v1 0.923, v2 0.9215, RLCD-pilot CE 0.9193", flush=True)
    if "lockbox_new_trained_calibrated" in summary:
        print("New-source part (cal):", summary["lockbox_new_trained_calibrated"]["overall"], flush=True)
    print("\nBy qtype (calibrated):", flush=True)
    for k, v in summary["lockbox_trained_calibrated"]["by_qtype"].items():
        b_acc = summary["lockbox_base"]["by_qtype"].get(k, {}).get("accuracy") if summary["lockbox_base"] else None
        delta = f" (base {b_acc:.4f}, delta {v['accuracy'] - b_acc:+.4f})" if b_acc is not None else ""
        print(f"  {k:<8} n={v['n']:<4} acc={v['accuracy']:.4f} ece={v['ece']:.4f} brier={v['brier']:.4f}{delta}", flush=True)
    print("\nBy use_case (calibrated):", flush=True)
    for k, v in summary["lockbox_trained_calibrated"]["by_use_case"].items():
        b_acc = summary["lockbox_base"]["by_use_case"].get(k, {}).get("accuracy") if summary["lockbox_base"] else None
        delta = f" (base {b_acc:.4f}, delta {v['accuracy'] - b_acc:+.4f})" if b_acc is not None else ""
        print(f"  {k:<10} n={v['n']:<4} acc={v['accuracy']:.4f} ece={v['ece']:.4f}{delta}", flush=True)
    print(f"\nEVAL_DONE -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
