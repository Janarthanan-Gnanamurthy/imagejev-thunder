"""Zero-shot base-model probe: does a different backbone start ahead before we pay to train it?

Scores an untouched vision-language model (no LoRA, no calibrator) on the lockbox and the
four paper benchmarks, with the pipeline's own prompts (vdm.models.prompts) and its LM-head
readout: the next-token logits of " A", " B", ... after "Answer:". Reports raw accuracy, ECE,
Brier and NLL overall and per use case, then prints every model probed so far side by side.

Why a separate script instead of eval_and_calibrate.py:
* The VDM wrapper's fast paths prefill a shared prefix, fork its KV cache and build M-RoPE
  positions by hand for Qwen3-VL. Qwen/Qwen3.5-4B (the base of H2O-Lightning-4B) is a hybrid
  model: 24 of its 32 layers are Gated DeltaNet linear attention with a recurrent state, it
  has no DeepStack, and it uses another tokenizer. None of that carries over.
* Here the model is loaded with AutoModelForImageTextToText and run through its own standard
  forward, one question per forward. Slower, but the same code reads both models.
* Run Qwen/Qwen3-VL-4B-Instruct through it too, with --parity-file pointing at a pipeline
  lockbox_preds.jsonl: matching argmax on its "base" rows shows the probe reads a model the
  same way the pipeline does, so the Qwen3.5 numbers are comparable.

Outputs under --out-dir/<tag>/: preds.jsonl (append-only, resumable), config.json, summary.json.

Example usage on Colab L4 (corpus staged, Visual-Jev cloned, as for eval_and_calibrate.py):

    python /content/imagejev-thunder/training/probe_base_model.py \\
        --model Qwen/Qwen3.5-4B --sets lockbox textvqa_k8
    python /content/imagejev-thunder/training/probe_base_model.py --compare-only
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

SETS = ("lockbox", "gqa_val", "snli_ve", "textvqa_k8", "tallyqa")
# Untouched Qwen3-VL-4B-Instruct through the pipeline at max_pixels=401408.
# lockbox: thunder_v2_a100 eval_summary.json "lockbox_base"; benchmarks: README baseline table.
PIPELINE_BASE = {"lockbox": 0.884, "gqa_val": 0.881, "snli_ve": 0.638, "textvqa_k8": 0.974, "tallyqa": 0.353}
ASSISTANT_TURN = "<|im_start|>assistant\n"
CONFIG_KEYS = ("model", "max_pixels", "opener")


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def default_tag(model_id: str, max_pixels: int, opener: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", model_id.rstrip("/").split("/")[-1])
    return f"{name}_px{max_pixels}" + ("_native" if opener == "native" else "")


def check_config(run_dir: str, wanted: dict[str, Any]) -> None:
    """Refuse to mix cached rows scored under another model, resolution or prompt."""
    path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(path):
        return
    prior = json.load(open(path, encoding="utf-8"))
    diff = {k: (prior.get(k), wanted[k]) for k in CONFIG_KEYS if prior.get(k) != wanted[k]}
    if diff:
        raise SystemExit(f"{run_dir} holds rows scored with {diff} (cached vs asked). Use another --tag.")


def set_max_pixels(image_processor, max_pixels: int) -> None:
    """The same two-step setting the notebook patch applies: transformers 5.x reads size["longest_edge"]."""
    image_processor.max_pixels = max_pixels
    if getattr(image_processor, "size", None) is not None and hasattr(image_processor.size, "longest_edge"):
        image_processor.size["longest_edge"] = max_pixels


def native_opener(processor) -> str:
    """What the model's own chat template puts after the assistant tag with thinking off.

    Empty for Qwen3-VL-Instruct; the empty think block for Qwen3.5-style templates.
    """
    attempts = (
        (getattr(processor, "tokenizer", None), "x"),
        (processor, "x"),
        (processor, [{"type": "text", "text": "x"}]),
    )
    for obj, content in attempts:
        if obj is None or not hasattr(obj, "apply_chat_template"):
            continue
        try:
            txt = obj.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            continue
        if isinstance(txt, list):
            txt = txt[0]
        if isinstance(txt, str) and ASSISTANT_TURN in txt:
            return txt.rsplit(ASSISTANT_TURN, 1)[1]
    raise SystemExit("Could not render the model's chat template to find its assistant opener; use --opener none.")


def with_opener(suffix: str, opener: str) -> str:
    """Insert `opener` between the assistant tag and the "Answer:" readout."""
    if not opener:
        return suffix
    head, sep, tail = suffix.rpartition(ASSISTANT_TURN)
    if not sep:
        raise ValueError("suffix has no assistant turn to open")
    return f"{head}{sep}{opener}{tail}"


def select(items: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """A fixed random subset of n items (all items when n <= 0), in file order."""
    if n <= 0 or n >= len(items):
        return items
    keep = sorted(random.Random(seed).sample(range(len(items)), n))
    return [items[i] for i in keep]


class Scorer:
    """An untouched backbone: one standard forward per question, LM-head logits of the option letters."""

    def __init__(self, model_id: str, max_pixels: int, opener: str, device: str = "cuda"):
        import torch
        import transformers
        from transformers import AutoConfig, AutoProcessor
        from vdm.models.prompts import CLAIM_OPTIONS, option_token_strings, prefix_text, suffix_text
        from vdm.models.vdm_model import K_MAX

        self.torch = torch
        self.device = device
        self.dtype = torch.bfloat16
        self.k_max = K_MAX
        self.claim_options = CLAIM_OPTIONS
        self.prefix_text = prefix_text
        self.suffix_text = suffix_text
        self.transformers_version = transformers.__version__

        try:
            cfg = AutoConfig.from_pretrained(model_id)
        except (ValueError, KeyError) as exc:
            raise SystemExit(
                f"transformers {transformers.__version__} does not know {model_id} ({exc}). "
                "Run `pip install -U transformers`, restart the runtime, and run again."
            )
        self.architecture = (getattr(cfg, "architectures", None) or ["?"])[0]
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer
        set_max_pixels(self.processor.image_processor, max_pixels)

        load = dict(dtype=self.dtype, attn_implementation="sdpa")
        try:
            model = transformers.AutoModelForImageTextToText.from_pretrained(model_id, **load)
        except (ValueError, KeyError):
            cls = getattr(transformers, self.architecture, None)
            if cls is None:
                raise SystemExit(
                    f"transformers {transformers.__version__} has no {self.architecture}. "
                    "Run `pip install -U transformers`, restart the runtime, and run again."
                )
            model = cls.from_pretrained(model_id, **load)
        self.model = model.to(device).eval()

        # The pipeline prompt is hand-written ChatML; it only fits a model whose tokenizer
        # keeps these as single special tokens.
        self.image_token = getattr(self.processor, "image_token", "<|image_pad|>")
        self.image_token_id = int(cfg.image_token_id)
        for s in ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", self.image_token):
            if len(self.tok(s, add_special_tokens=False)["input_ids"]) != 1:
                raise SystemExit(f"{s!r} is not a single token for {model_id}; the pipeline prompt does not fit it.")
        if self.tok.convert_tokens_to_ids(self.image_token) != self.image_token_id:
            raise SystemExit(f"{self.image_token!r} does not map to config.image_token_id={self.image_token_id}.")
        option_ids = []
        for s in option_token_strings(K_MAX):
            ids = self.tok(s, add_special_tokens=False)["input_ids"]
            if len(ids) != 1:
                raise SystemExit(f"option string {s!r} is not a single token for {model_id}: {ids}")
            option_ids.append(ids[0])
        self.option_ids = torch.tensor(option_ids, device=device)
        self.opener_text = native_opener(self.processor) if opener == "native" else ""
        self.pass_mm = True
        self.pass_keep = True
        self.shown_grid = False

    def recover(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _forward(self, ids, pixel_values, grid):
        """Last-position logits. Drops a keyword the model's forward does not take, once."""
        torch = self.torch
        kw = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
            "use_cache": False,
        }
        if self.pass_mm:
            kw["mm_token_type_ids"] = (ids == self.image_token_id).to(torch.int32)
        if self.pass_keep:
            kw["logits_to_keep"] = 1
        try:
            out = self.model(**kw)
        except TypeError as exc:
            if self.pass_mm and "mm_token_type_ids" in str(exc):
                self.pass_mm = False
                return self._forward(ids, pixel_values, grid)
            if self.pass_keep and "logits_to_keep" in str(exc):
                self.pass_keep = False
                return self._forward(ids, pixel_values, grid)
            raise
        return out.logits[0, -1]

    def score(self, image, questions: list[dict[str, Any]], shared_context: str = "") -> list[list[float]]:
        torch = self.torch
        pre = self.prefix_text(shared_context, n_images=1)
        if self.image_token != "<|image_pad|>":
            pre = pre.replace("<|image_pad|>", self.image_token)
        enc = self.processor(text=[pre], images=[image], return_tensors="pt")
        prefix_ids = enc["input_ids"][0]
        pixel_values = enc["pixel_values"].to(self.device, self.dtype)
        grid = enc["image_grid_thw"].to(self.device)
        if not self.shown_grid:
            ip = self.processor.image_processor
            t, h, w = (int(v) for v in grid[0].tolist())
            patch = int(getattr(ip, "patch_size", 16))
            merge = int(getattr(ip, "merge_size", 2))
            print(
                f"[PROBE] first image -> {t * h * w // (merge * merge)} visual tokens, "
                f"{h * patch}x{w * patch} px read",
                flush=True,
            )
            self.shown_grid = True

        out = []
        with torch.inference_mode():
            for q in questions:
                opts = (
                    self.claim_options
                    if q["qtype"] == "claim" and not q.get("candidates")
                    else list(q["candidates"])
                )
                if len(opts) > self.k_max:
                    raise ValueError(f"{len(opts)} options exceeds K_MAX={self.k_max}")
                suf = with_opener(self.suffix_text(q["instruction"], opts, q["qtype"]), self.opener_text)
                suf_ids = torch.tensor(self.tok(suf, add_special_tokens=False)["input_ids"], dtype=torch.long)
                ids = torch.cat([prefix_ids, suf_ids])[None].to(self.device)
                logits = self._forward(ids, pixel_values, grid)
                picked = logits.index_select(-1, self.option_ids[: len(opts)].to(logits.device))
                out.append(picked.float().tolist())
        return out


def _row(tag: str, set_name: str, it: dict[str, Any], logits: list[float]) -> dict[str, Any]:
    z = np.asarray(logits, dtype=np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    pick = int(np.argmax(p))
    label = int(it["label"])
    meta = it.get("meta") or {}
    return {
        "model": tag,
        "set": set_name,
        "split": set_name,
        "item_id": it["item_id"],
        "parent_image_id": it.get("parent_image_id") or it["item_id"],
        "source": it.get("source"),
        "qtype": it.get("qtype") or "choice",
        "use_case": meta.get("use_case") or "unknown",
        "modality": meta.get("modality") or "image",
        "k": len(logits),
        "label": label,
        "pred": pick,
        "correct": pick == label,
        "confidence": round(float(p[pick]), 6),
        "lm_option_logits": [round(float(x), 6) for x in logits],
    }


def score_set(scorer, set_name: str, items: list[dict[str, Any]], preds_path: str, tag: str,
              log_every: int = 100) -> tuple[list[dict[str, Any]], int, int]:
    """Score the items not cached in preds_path. Returns (rows for these items, n failed, n scored now)."""
    latest: dict[str, dict[str, Any]] = {}
    if os.path.isfile(preds_path):
        for r in _read_jsonl(preds_path):
            if r.get("set") == set_name:
                latest[r["item_id"]] = r          # append-only file: the last row per item wins
    groups: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        if it["item_id"] not in latest:
            groups[(str(it["image_path"]), str(it.get("shared_context") or ""))].append(it)
    todo = sum(len(v) for v in groups.values())
    print(
        f"[PROBE:{set_name}] {len(items):,} items, {len(items) - todo:,} cached, "
        f"{todo:,} to score in {len(groups):,} image groups",
        flush=True,
    )

    failed = failed_groups = scored = 0
    t0 = time.time()
    os.makedirs(os.path.dirname(preds_path) or ".", exist_ok=True)
    with open(preds_path, "a", encoding="utf-8") as fh:
        for g_idx, ((image_path, ctx), rows) in enumerate(groups.items(), start=1):
            questions = [
                {"qtype": it["qtype"], "instruction": it["instruction"], "candidates": it.get("candidates")}
                for it in rows
            ]
            try:
                with Image.open(image_path) as im:
                    image = im.convert("RGB")
                logits = scorer.score(image, questions, ctx)
            except Exception as exc:
                failed += len(rows)
                failed_groups += 1
                print(f"  [{set_name}] {image_path}: {type(exc).__name__}: {exc}", flush=True)
                scorer.recover()
                if scored == 0 and failed_groups >= 3:
                    raise RuntimeError(f"the first {failed_groups} image groups all failed; stopping") from exc
                continue
            for it, lg in zip(rows, logits):
                row = _row(tag, set_name, it, lg)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                latest[it["item_id"]] = row
            scored += len(rows)
            if g_idx % log_every == 0:
                fh.flush()
                rate = (time.time() - t0) / max(scored, 1)
                print(
                    f"  [{set_name}] {g_idx:,}/{len(groups):,} groups, {rate:.2f}s/item, "
                    f"~{rate * (todo - scored - failed) / 60:.0f} min left",
                    flush=True,
                )
    rows_out = [latest[it["item_id"]] for it in items if it["item_id"] in latest]
    return rows_out, failed, scored


def parity_report(rows: list[dict[str, Any]], parity_file: str) -> dict[str, Any] | None:
    """Compare probe rows with the pipeline's "base" rows for the same items."""
    ref: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(parity_file):
        if r.get("model") == "base" and not r.get("error"):
            ref[r["item_id"]] = r
    pairs = [(r, ref[r["item_id"]]) for r in rows if r["item_id"] in ref]
    if not pairs:
        print(f"[PARITY] no lockbox items in common with {parity_file}", flush=True)
        return None
    diffs = [
        abs(a - b)
        for r, p in pairs
        if len(r["lm_option_logits"]) == len(p["lm_option_logits"])
        for a, b in zip(r["lm_option_logits"], p["lm_option_logits"])
    ]
    out = {
        "n": len(pairs),
        "argmax_agreement": round(float(np.mean([r["pred"] == p["pred"] for r, p in pairs])), 4),
        "median_abs_logit_diff": round(float(np.median(diffs)), 4) if diffs else None,
        "p99_abs_logit_diff": round(float(np.percentile(diffs, 99)), 4) if diffs else None,
        "accuracy_probe": round(float(np.mean([r["correct"] for r, _ in pairs])), 4),
        "accuracy_pipeline": round(float(np.mean([bool(p["correct"]) for _, p in pairs])), 4),
    }
    print(
        f"[PARITY] {out['n']:,} items: argmax agreement {out['argmax_agreement']:.4f}, "
        f"median |dlogit| {out['median_abs_logit_diff']}, accuracy probe {out['accuracy_probe']:.4f} "
        f"vs pipeline {out['accuracy_pipeline']:.4f}. Agreement >= 0.98 means the probe reads "
        "the model the way the pipeline does.",
        flush=True,
    )
    return out


def print_comparison(out_dir: str) -> None:
    summaries = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*", "summary.json"))):
        summaries.append(json.load(open(path, encoding="utf-8")))
    if not summaries:
        print(f"[COMPARE] no summary.json under {out_dir}", flush=True)
        return
    print("\n=== BASE-MODEL PROBE (zero-shot, raw) ===", flush=True)
    for i, s in enumerate(summaries, start=1):
        print(f"  [{i}] {s['tag']}  ({s['model']}, max_pixels={s['max_pixels']}, opener={s['opener_text']!r})")
    cols = [f"[{i}]" for i in range(1, len(summaries) + 1)]
    print(f"{'':<24}{'pipeline':>9}" + "".join(f"{c:>14}" for c in cols), flush=True)

    def cell(s, set_name, key="accuracy", sub=None):
        m = (s.get("sets") or {}).get(set_name)
        if not m:
            return f"{'-':>14}"
        m = m.get("overall") if sub is None else (m.get("by_use_case") or {}).get(sub)
        if not m or m.get(key) is None:
            return f"{'-':>14}"
        txt = f"{m[key]:.4f} ({m['n']})" if key == "accuracy" else f"{m[key]:.4f}"
        return f"{txt:>14}"

    for set_name in SETS:
        if not any(set_name in (s.get("sets") or {}) for s in summaries):
            continue
        ref = PIPELINE_BASE.get(set_name)
        print(f"{set_name + ' acc':<24}{ref:>9.3f}" + "".join(cell(s, set_name) for s in summaries), flush=True)
        for key in ("ece", "nll"):
            print(f"{'  ' + key:<24}{'':>9}" + "".join(cell(s, set_name, key) for s in summaries), flush=True)
        if set_name == "lockbox":
            uses = sorted({u for s in summaries for u in ((s.get("sets") or {}).get("lockbox") or {}).get("by_use_case", {})})
            for u in uses:
                print(f"{'  ' + u:<24}{'':>9}" + "".join(cell(s, "lockbox", sub=u) for s in summaries), flush=True)
    def slowest(s):
        return max([(m.get("sec_per_item") or 0.0) for m in (s.get("sets") or {}).values()] or [0.0])

    print(f"{'sec/item (slowest set)':<24}{'':>9}" + "".join(f"{slowest(s):>14.2f}" for s in summaries), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-shot probe of an untouched base model on lockbox + paper benchmarks.")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tag", default="", help="Output folder name; default <model>_px<max_pixels>[_native].")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/imagejev-thunder/runs/base_probe")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    ap.add_argument("--max-pixels", type=int, default=401408)
    ap.add_argument(
        "--opener",
        choices=("none", "native"),
        default="none",
        help="none: the pipeline prompt exactly. native: also insert the model's own thinking-off "
        "assistant opener (for Qwen3.5, the empty think block) before 'Answer:'.",
    )
    ap.add_argument("--max-items", type=int, default=0, help="Fixed random subset per set, for smoke tests (0 = all).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-corpus", default="/content/corpus_local")
    ap.add_argument("--vdm-code", default="/content/Visual-Jev/code")
    ap.add_argument("--vdm-root", default="/content/vdm_root")
    ap.add_argument(
        "--parity-file",
        default="",
        help="A pipeline lockbox_preds.jsonl with 'base' rows at the same max_pixels, "
        "e.g. runs/thunder_v2_a100/eval/lockbox_preds.jsonl. Only meaningful for Qwen3-VL-4B-Instruct.",
    )
    ap.add_argument("--compare-only", action="store_true", help="Print the side-by-side table and exit.")
    args = ap.parse_args()

    if args.compare_only:
        print_comparison(args.out_dir)
        return

    tag = args.tag or default_tag(args.model, args.max_pixels, args.opener)
    run_dir = os.path.join(args.out_dir, tag)
    os.makedirs(run_dir, exist_ok=True)
    wanted = {"model": args.model, "max_pixels": args.max_pixels, "opener": args.opener}
    check_config(run_dir, wanted)

    from training import apply_vdm_overlay

    apply_vdm_overlay(args.vdm_code)
    if args.vdm_code not in sys.path:
        sys.path.insert(0, args.vdm_code)
    from training.eval_and_calibrate import _summarize_metrics
    from vdm.training.quality.calibrate import expected_calibration_error
    from vdm.training.quality.prepare import DEFAULT_RULES

    rules = json.load(open(DEFAULT_RULES, encoding="utf-8"))

    loaded: dict[str, list[dict[str, Any]]] = {}
    if "lockbox" in args.sets:
        path = os.path.join(args.local_corpus, "lockbox.jsonl")
        if not os.path.isfile(path):
            raise SystemExit(f"Missing {path}. Stage the corpus first (stage_from_drive.py).")
        loaded["lockbox"] = _read_jsonl(path)
    benches = [s for s in args.sets if s != "lockbox"]
    if benches:
        from training.eval_paper_gates import ensure_paper_benchmarks

        for name, path, keep in ensure_paper_benchmarks(args.vdm_root, args.vdm_code, set(benches)):
            loaded[name] = [r for r in _read_jsonl(path) if keep(r)]

    print(f"[LOAD] {args.model} (no adapter), max_pixels={args.max_pixels}, opener={args.opener}", flush=True)
    scorer = Scorer(args.model, args.max_pixels, args.opener)
    print(f"[LOAD] {scorer.architecture}, transformers {scorer.transformers_version}, "
          f"assistant opener {scorer.opener_text!r}", flush=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({**wanted, "opener_text": scorer.opener_text, "architecture": scorer.architecture,
                   "transformers": scorer.transformers_version}, fh, indent=2)
        fh.write("\n")

    summary_path = os.path.join(run_dir, "summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.isfile(summary_path) else {}
    summary.update({"tag": tag, "model": args.model, "max_pixels": args.max_pixels,
                    "opener": args.opener, "opener_text": scorer.opener_text})
    summary.setdefault("sets", {})
    preds_path = os.path.join(run_dir, "preds.jsonl")

    for set_name in args.sets:
        items = select(loaded[set_name], args.max_items, args.seed)
        t0 = time.time()
        rows, failed, scored = score_set(scorer, set_name, items, preds_path, tag)
        metrics = _summarize_metrics(rows, calibrator_head=None, rules=rules,
                                     probabilities_fn=None, ece_fn=expected_calibration_error)
        metrics["n_selected"] = len(items)
        metrics["n_failed"] = failed
        prior = summary["sets"].get(set_name) or {}
        metrics["sec_per_item"] = round((time.time() - t0) / scored, 3) if scored else prior.get("sec_per_item")
        if set_name == "lockbox" and args.parity_file:
            metrics["parity"] = parity_report(rows, args.parity_file)
        summary["sets"][set_name] = metrics
        ov = metrics.get("overall") or {}
        if ov:
            print(f"[PROBE:{set_name}] accuracy {ov['accuracy']:.4f} (pipeline Qwen3-VL base "
                  f"{PIPELINE_BASE[set_name]:.3f}), ECE {ov['ece']:.4f}, NLL {ov['nll']:.4f}, "
                  f"n={ov['n']:,}, failed {failed:,}", flush=True)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")

    print(f"PROBE_DONE -> {summary_path}", flush=True)
    print_comparison(args.out_dir)


if __name__ == "__main__":
    main()
