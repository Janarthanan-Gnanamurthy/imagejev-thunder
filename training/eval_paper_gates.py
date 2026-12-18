"""Evaluate trained LoRA on the four Visual Jev paper benchmarks & PLAN.md ship gates.

Benchmarks (100% held-out, never trained on):
  1. GQA val (K in {2,3,4,5,6,8}) -> ship gate: accuracy >= 0.89
  2. SNLI-VE test (image-isolated from snli_ve_train) -> ship gate: accuracy >= 0.78
  3. TextVQA val (K=8, Task-OOD)
  4. TallyQA short (K=6, Task-OOD counting)

Resumes from `RUN_DIR/eval/paper_preds.jsonl` so Colab disconnects lose zero progress.
Applies `RUN_DIR/calibrator.json` if present to report calibrated ECE alongside raw accuracy.
When that calibrator is a residual head, trained rows also capture the readout
residual it reads; cached rows without those features are scored again unless
`--no-residual` is set (those rows then use the head's base temperature).

Example usage on Colab L4:

    python /content/imagejev-thunder/training/eval_paper_gates.py \\
        --run-dir /content/drive/MyDrive/imagejev-thunder/runs/thunder_v1 \\
        --vdm-code /content/Visual-Jev/code \\
        --vdm-root /content/vdm_root
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
import torch
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training import apply_vdm_overlay

# Reference numbers from README.md (same seed-0 builds)
REFERENCE = {
    "gqa_val": {"base": 0.881, "raw_4b": 0.912, "gate": 0.89},
    "snli_ve": {"base": 0.638, "raw_4b": 0.803, "gate": 0.78},
    "textvqa_k8": {"base": 0.974, "raw_4b": 0.971, "gate": None},
    "tallyqa": {"base": 0.353, "raw_4b": 0.349, "gate": None},
}


def _fetch(url: str, dest: str) -> None:
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        print(f"[CACHE] {dest}", flush=True)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[FETCH] {url}", flush=True)
    urllib.request.urlretrieve(url, dest)


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ensure_paper_benchmarks(
    root: str,
    code: str,
    selected: set[str],
) -> list[tuple[str, str, Any]]:
    """Download and build any requested paper benchmarks missing under `root`."""
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ["VDM_ROOT"] = root
    os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    if code not in sys.path:
        sys.path.insert(0, code)

    sets: list[tuple[str, str, Any]] = []

    if "gqa_val" in selected:
        gqa_items = os.path.join(root, "work", "gqa_k", "gqa_items.jsonl")
        if not os.path.isfile(gqa_items):
            print("[BUILD] GQA val (K=2,3,4,5,6,8) ...", flush=True)
            snapshot_download(
                "lmms-lab/GQA",
                repo_type="dataset",
                local_dir=os.path.join(root, "data", "gqa_hf"),
                allow_patterns=["val_balanced_images/*.parquet", "val_balanced_instructions/*.parquet"],
            )
            sg_dir = os.path.join(root, "data", "gqa")
            if not os.path.isfile(os.path.join(sg_dir, "val_sceneGraphs.json")):
                z = os.path.join(sg_dir, "sceneGraphs.zip")
                for url in (
                    "https://nlp.stanford.edu/data/gqa/sceneGraphs.zip",
                    "https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip",
                ):
                    try:
                        _fetch(url, z)
                        break
                    except Exception as exc:
                        print(f"  sceneGraphs retry: {exc}", flush=True)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(sg_dir)
                for dp, _, names in os.walk(sg_dir):
                    for nm in names:
                        if nm.endswith("_sceneGraphs.json") and dp != sg_dir:
                            os.replace(os.path.join(dp, nm), os.path.join(sg_dir, nm))

            bg = os.path.join(code, "vdm", "data", "build_gqa.py")
            src = open(bg, encoding="utf-8").read()
            old = 'print(f"\\n=== {split} ===", flush=True)'
            if "n_images <= 0" not in src and old in src:
                src = src.replace(old, 'if n_images <= 0:\n            continue\n        ' + old, 1)
                open(bg, "w", encoding="utf-8").write(src)

            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "vdm.data.build_gqa",
                    "--out",
                    os.path.join(root, "work", "gqa_k"),
                    "--n_train_images",
                    "0",
                    "--n_eval_images",
                    "1200",
                    "--k_choices",
                    "2,3,4,5,6,8",
                    "--seed",
                    "0",
                ],
                cwd=code,
            )
        sets.append(
            (
                "gqa_val",
                gqa_items,
                lambda r: (r.get("meta") or {}).get("split") == "val"
                and r.get("intervention", "none") == "none",
            )
        )

    if "snli_ve" in selected:
        snli_out = os.path.join(root, "work", "other", "snli_ve_test.jsonl")
        if not os.path.isfile(snli_out):
            print("[BUILD] SNLI-VE test (image-isolated from train) ...", flush=True)
            hf_hub_download(
                "HuggingFaceM4/SNLI-VE",
                "snli_ve_test.jsonl",
                repo_type="dataset",
                local_dir=os.path.join(root, "data", "snli_ve"),
            )
            flickr = os.path.join(root, "data", "flickr30k")
            os.makedirs(flickr, exist_ok=True)
            if not any(f.endswith(".jpg") for _, _, fs in os.walk(flickr) for f in fs):
                hf_hub_download(
                    "nlphuji/flickr30k",
                    "flickr30k-images.zip",
                    repo_type="dataset",
                    local_dir=flickr,
                )
                with zipfile.ZipFile(os.path.join(flickr, "flickr30k-images.zip")) as zf:
                    zf.extractall(flickr)
            jpg_dirs = [d for d, _, fs in os.walk(flickr) if any(f.endswith(".jpg") for f in fs)]
            image_dir = max(jpg_dirs, key=lambda d: len(glob.glob(os.path.join(d, "*.jpg"))))

            from vdm.data.build_other import build_snli_ve
            from vdm.data.schema import write_jsonl

            train_ids: set[str] = set()
            train_path = os.path.join(root, "work", "other", "snli_ve_train.jsonl")
            if os.path.isfile(train_path):
                for line in open(train_path, encoding="utf-8"):
                    if line.strip():
                        train_ids.add(str(json.loads(line)["parent_image_id"]))
            te = [
                it
                for it in build_snli_ve(
                    os.path.join(root, "data", "snli_ve", "snli_ve_test.jsonl"),
                    image_dir,
                    "val",
                    2000,
                    0,
                )
                if str(it.parent_image_id) not in train_ids
            ]
            os.makedirs(os.path.dirname(snli_out), exist_ok=True)
            write_jsonl(snli_out, te)
        sets.append(("snli_ve", snli_out, lambda _r: True))

    if "textvqa_k8" in selected:
        tv_out = os.path.join(root, "work", "other_k8", "textvqa_taskood.jsonl")
        if not os.path.isfile(tv_out):
            print("[BUILD] TextVQA val (K=8, Task-OOD) ...", flush=True)
            tv_dir = os.path.join(root, "data", "textvqa")
            tv_json = os.path.join(tv_dir, "TextVQA_0.5.1_val.json")
            tv_zip = os.path.join(tv_dir, "train_val_images.zip")
            _fetch("https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_val.json", tv_json)
            if not any(f.endswith(".jpg") for _, _, fs in os.walk(tv_dir) for f in fs):
                _fetch("https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip", tv_zip)
                with zipfile.ZipFile(tv_zip) as zf:
                    zf.extractall(tv_dir)
            tv_dirs = [d for d, _, fs in os.walk(tv_dir) if any(f.endswith(".jpg") for f in fs)]
            tv_root = max(tv_dirs, key=lambda d: len(glob.glob(os.path.join(d, "*.jpg"))))
            from vdm.data.build_other import build_textvqa
            from vdm.data.schema import write_jsonl

            tv = build_textvqa(tv_json, tv_root, "val", 2500, 8, 0)
            os.makedirs(os.path.dirname(tv_out), exist_ok=True)
            write_jsonl(tv_out, tv)
        sets.append(
            ("textvqa_k8", tv_out, lambda r: r.get("intervention", "none") == "none")
        )

    if "tallyqa" in selected:
        tally_out = os.path.join(root, "work", "tallyqa", "tallyqa.jsonl")
        if not os.path.isfile(tally_out):
            print("[BUILD] TallyQA short (K=6, Task-OOD counting) ...", flush=True)
            tally_dir = os.path.join(root, "data", "tallyqa")
            if not glob.glob(os.path.join(tally_dir, "**", "*.parquet"), recursive=True):
                snapshot_download("Schnowflake/TallyQA_short", repo_type="dataset", local_dir=tally_dir)
            pq_file = sorted(glob.glob(os.path.join(tally_dir, "**", "*.parquet"), recursive=True))[0]
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "vdm.data.build_tallyqa",
                    "--parquet",
                    pq_file,
                    "--out",
                    os.path.join(root, "work", "tallyqa"),
                    "--k",
                    "6",
                    "--seed",
                    "0",
                ],
                cwd=code,
            )
        sets.append(("tallyqa", tally_out, lambda _r: True))

    return sets


def main() -> None:
    ap = argparse.ArgumentParser(description="Score thunder LoRA on the 4 Visual Jev paper benchmarks & ship gates.")
    ap.add_argument("--run-dir", required=True, help="Trained run directory on Drive (contains lora/ and optional calibrator.json).")
    ap.add_argument("--lora-subdir", default="lora")
    ap.add_argument("--vdm-code", default="/content/Visual-Jev/code")
    ap.add_argument("--vdm-root", default="/content/vdm_root")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=401408)
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        default=["gqa_val", "snli_ve", "textvqa_k8", "tallyqa"],
        choices=["gqa_val", "snli_ve", "textvqa_k8", "tallyqa"],
    )
    ap.add_argument(
        "--with-base",
        action="store_true",
        help="Also score untouched base Qwen3-VL-4B (takes ~2x longer; off by default since base numbers are known).",
    )
    ap.add_argument(
        "--no-residual",
        action="store_true",
        help="Do not capture residuals for a residual calibrator; reuse cached rows as they are.",
    )
    ap.add_argument(
        "--out-tag",
        default="",
        help="Read calibrator_<tag>.json and write eval_<tag>/ and paper_gates_<tag>.json, matching "
        "eval_and_calibrate.py --out-tag, so a probe run neither reuses nor overwrites the main eval.",
    )
    ap.add_argument(
        "--read-mode",
        choices=("causal", "bidirectional"),
        default="causal",
        help="How the model reads each prompt; use the same mode as eval_and_calibrate.py.",
    )
    ap.add_argument(
        "--rationale",
        choices=("off", "greedy", "sample"),
        default="off",
        help="RLCD read, as in eval_and_calibrate.py; rationales are cached per benchmark.",
    )
    ap.add_argument("--rationale-max-tokens", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=32)
    args = ap.parse_args()
    suffix = f"_{args.out_tag}" if args.out_tag else ""

    # Cached predictions do not record resolution: refuse to mix them across --max-pixels.
    out_summary = os.path.join(args.run_dir, f"paper_gates{suffix}.json")
    if os.path.isfile(out_summary):
        prior = json.load(open(out_summary, encoding="utf-8"))
        prior_px = prior.get("max_pixels")
        prior_mode = prior.get("read_mode", "causal")
        prior_rat = prior.get("rationale", "off")
        if ((prior_px is not None and int(prior_px) != args.max_pixels) or prior_mode != args.read_mode
                or prior_rat != args.rationale):
            raise SystemExit(
                f"{out_summary} was scored at max_pixels={prior_px}, read_mode={prior_mode}, rationale={prior_rat}; "
                f"this run asks for {args.max_pixels}, {args.read_mode}, {args.rationale}. "
                "Pass --out-tag so cached rows are not mixed."
            )
    if args.rationale != "off" and (args.read_mode != "causal" or args.with_base):
        raise SystemExit("--rationale needs --read-mode causal and no --with-base")

    apply_vdm_overlay(args.vdm_code)
    if args.vdm_code not in sys.path:
        sys.path.insert(0, args.vdm_code)

    from peft import PeftModel
    from vdm.models.vdm_model import VDM
    from vdm.training.quality.calibrate import (
        FEATURE_VERSION,
        compress_residual,
        expected_calibration_error,
        head_needs_residual,
        probabilities,
    )
    from vdm.training.quality.prepare import DEFAULT_RULES

    rules = json.load(open(DEFAULT_RULES, encoding="utf-8"))
    lora_dir = os.path.join(args.run_dir, args.lora_subdir)
    if not os.path.isfile(os.path.join(lora_dir, "adapter_config.json")):
        raise SystemExit(f"LoRA weights not found at {lora_dir}")

    calibrator_head = None
    calib_file = os.path.join(args.run_dir, f"calibrator{suffix}.json")
    if os.path.isfile(calib_file):
        calibrator_head = json.load(open(calib_file, encoding="utf-8"))
        print(f"[CALIB] Loaded calibrator from {calib_file}", flush=True)

    sets = ensure_paper_benchmarks(args.vdm_root, args.vdm_code, set(args.benchmarks))

    print(f"[LOAD] Loading {args.model} + LoRA from {lora_dir} (max_pixels={args.max_pixels}) ...", flush=True)
    model = VDM(args.model, device="cuda", dtype=torch.bfloat16)
    model.processor.image_processor.max_pixels = args.max_pixels
    model.backbone = PeftModel.from_pretrained(model.backbone, lora_dir).eval()
    model.backbone.to(device="cuda", dtype=torch.bfloat16)

    model.read_mode = args.read_mode
    print(f"[LOAD] read mode: {args.read_mode}", flush=True)

    feature_fn = None
    if head_needs_residual(calibrator_head) and not args.no_residual:
        spec = calibrator_head.get("feature_spec") or {}
        if spec.get("feature_version") != FEATURE_VERSION:
            print(
                f"[CALIB] calibrator features are version {spec.get('feature_version')}, this code writes "
                f"{FEATURE_VERSION}; skipping residual capture (rows use the base temperature)",
                flush=True,
            )
        else:
            layers = tuple(int(i) for i in spec["layers"])
            model.capture_layers = layers

            def feature_fn(out):
                return compress_residual(out["residual"].float().cpu().numpy(), len(layers))

            print(f"[CALIB] Residual calibrator: capturing readout residuals at layers {list(layers)}", flush=True)

    eval_dir = os.path.join(args.run_dir, f"eval{suffix}")
    os.makedirs(eval_dir, exist_ok=True)
    out_jsonl = os.path.join(eval_dir, "paper_preds.jsonl")

    # Append-only cache: a re-scored row follows the stale one, so the last row per key wins.
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    stale: set[tuple[str, str, str]] = set()
    if os.path.isfile(out_jsonl):
        for r in _read_jsonl(out_jsonl):
            if r.get("error"):
                continue
            key = (r["model"], r["benchmark"], r["item_id"])
            if feature_fn is not None and r["model"] == "trained" and r.get("feat_v") != FEATURE_VERSION:
                stale.add(key)
                continue
            latest[key] = r
    stale -= latest.keys()
    seen: set[tuple[str, str, str]] = set(latest)
    all_preds: list[dict[str, Any]] = list(latest.values())
    if stale:
        print(f"[EVAL] re-scoring {len(stale):,} cached trained rows that lack residual features", flush=True)

    tags = ("base", "trained") if args.with_base else ("trained",)
    prep_kw: dict[str, Any] = {}
    rationale_stats: dict[str, Any] = {}
    if args.rationale != "off":
        from vdm.training.rlcd import fill_rationales, native_opener

        prep_kw = {"reason": True, "opener": native_opener(model.processor)}
        print(f"[RATIONALE] {args.rationale}, <= {args.rationale_max_tokens} tokens, opener={prep_kw['opener']!r}", flush=True)

    def _run_group(group):
        return model.run_group(group)

    for bench_name, path, keep_fn in sets:
        items = [r for r in _read_jsonl(path) if keep_fn(r)]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            groups[(str(it["image_path"]), str(it.get("shared_context") or ""))].append(it)
        print(
            f"[BENCH:{bench_name}] {len(items):,} items across {len(groups):,} groups",
            flush=True,
        )
        rationales = None
        if args.rationale != "off":
            rationales, rationale_stats[bench_name] = fill_rationales(
                model, items, os.path.join(eval_dir, f"rationales_paper_{bench_name}.jsonl"), tag=lora_dir,
                decode=args.rationale, max_new_tokens=args.rationale_max_tokens,
                opener=prep_kw["opener"], batch_size=args.gen_batch,
            )
            print(f"[RATIONALE] {bench_name}: {rationale_stats[bench_name]}", flush=True)
        t0 = time.time()
        with open(out_jsonl, "a", encoding="utf-8") as fh:
            for g_idx, ((image_path, shared_ctx), rows) in enumerate(groups.items(), start=1):
                need = {
                    tag: any((tag, bench_name, it["item_id"]) not in seen for it in rows)
                    for tag in tags
                }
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
                    group = model.prepare_group(image, questions, shared_context=shared_ctx, **prep_kw)
                    outputs = {}
                    if need.get("base"):
                        with model.backbone.disable_adapter():
                            outputs["base"] = _run_group(group)
                    if need.get("trained"):
                        outputs["trained"] = _run_group(group)
                for tag, out in outputs.items():
                    feats = feature_fn(out) if (feature_fn is not None and tag == "trained") else None
                    for i, it in enumerate(rows):
                        key = (tag, bench_name, it["item_id"])
                        if key in seen:
                            continue
                        k = int(group.n_options[i])
                        logits = [round(float(x), 6) for x in out["lm_option_logits"][i, :k].float().tolist()]
                        probs = torch.softmax(torch.tensor(logits, dtype=torch.float64), dim=-1).numpy()
                        pick = int(np.argmax(probs))
                        rec = {
                            "model": tag,
                            "benchmark": bench_name,
                            "item_id": it["item_id"],
                            "qtype": it.get("qtype") or "choice",
                            "label": int(it["label"]),
                            "pred": pick,
                            "correct": bool(pick == int(it["label"])),
                            "confidence": round(float(probs[pick]), 6),
                            "lm_option_logits": logits,
                        }
                        if feats is not None:
                            rec["features"] = [round(float(v), 5) for v in feats[i]]
                            rec["feat_v"] = FEATURE_VERSION
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_preds.append(rec)
                        seen.add(key)
                if g_idx % 50 == 0:
                    fh.flush()
                    print(
                        f"  [{bench_name}] {g_idx:,}/{len(groups):,} groups ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
            fh.flush()

    # Aggregate & verify ship gates
    by_bench: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in all_preds:
        by_bench[(r["model"], r["benchmark"])].append(r)

    results: dict[str, Any] = {}
    gates_ok = True
    print("\n=== FOUR PAPER BENCHMARKS & SHIP GATES ===", flush=True)
    print(f"{'Benchmark':<12} {'N':>6} {'Base(ref)':>10} {'4b-raw':>9} {'Thunder':>9} {'ECE(raw)':>9} {'ECE(cal)':>9} {'Gate':>10}", flush=True)
    for bench_name in args.benchmarks:
        rows = by_bench.get(("trained", bench_name), [])
        if not rows:
            continue
        corr = np.asarray([1.0 if r["correct"] else 0.0 for r in rows], dtype=np.float64)
        raw_conf = np.asarray([float(r["confidence"]) for r in rows], dtype=np.float64)
        acc = float(corr.mean())
        raw_ece = float(expected_calibration_error(raw_conf, corr, int(rules.get("ece_bins", 10))))

        cal_ece = None
        if calibrator_head is not None:
            cal_confs = []
            for r in rows:
                rec = {"qtype": r["qtype"], "logits": r["lm_option_logits"], "label": r["label"], "modality": "image"}
                if r.get("features") is not None:
                    rec["features"] = r["features"]
                p = probabilities(rec, calibrator_head, rules)
                cal_confs.append(float(p[int(np.argmax(p))]))
            cal_ece = float(expected_calibration_error(np.asarray(cal_confs), corr, int(rules.get("ece_bins", 10))))

        ref = REFERENCE[bench_name]
        gate = ref["gate"]
        gate_str = "OOD"
        passed = True
        if gate is not None:
            passed = acc >= gate
            gates_ok = gates_ok and passed
            gate_str = f"PASS(>={gate})" if passed else f"FAIL(<{gate})"

        results[bench_name] = {
            "n": len(rows),
            "accuracy": round(acc, 4),
            "raw_ece": round(raw_ece, 4),
            "calibrated_ece": round(cal_ece, 4) if cal_ece is not None else None,
            "ref_base": ref["base"],
            "ref_visual_jev_4b_raw": ref["raw_4b"],
            "gate_threshold": gate,
            "gate_passed": passed,
        }
        cal_s = f"{cal_ece:.4f}" if cal_ece is not None else "n/a"
        print(
            f"{bench_name:<12} {len(rows):>6} {ref['base']:>10.3f} {ref['raw_4b']:>9.3f} "
            f"{acc:>9.4f} {raw_ece:>9.4f} {cal_s:>9} {gate_str:>10}",
            flush=True,
        )

    payload = {
        "lora_dir": lora_dir,
        "max_pixels": args.max_pixels,
        "read_mode": args.read_mode,
        "rationale": args.rationale,
        "rationale_stats": rationale_stats or None,
        "ship_gates_passed": gates_ok,
        "benchmarks": results,
    }
    with open(out_summary, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    print(f"\nSHIP_GATES_PASSED = {gates_ok}", flush=True)
    print(f"PAPER_EVAL_DONE -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
