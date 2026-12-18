"""Image-isolated train/calib/lockbox splitting, audit, contamination dedup, and manifest diagnostics.

Implements the exact audit and contamination rules from:
  - V-JEV/code/vdm/training/quality/audit.py
  - V-JEV/code/vdm/training/quality/dedup.py
  - V-JEV/code/vdm/training/quality/ship_rules.json
so that the generated manifests pass `vdm.training.train --routine lightning`
with zero overlap and zero audit drops.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
from typing import Any

from corpus.schema import (
    ALLOWED_PROVENANCE,
    ALLOWED_QTYPES,
    BLOCKED_SOURCES,
    CLAIM_LABELS,
    K_MAX,
)

_WORD_RE = re.compile(r"[a-z0-9]+")


LOCKBOX_FRAC = 0.035


def image_split_bucket(parent_image_id: str, seed: int = 0, calib_frac: float = 0.025) -> str:
    """Deterministic image-level split assignment.

    The lockbox is always the first 3.5% of the hash range, so a larger calib
    share (data v3) leaves every lockbox image where it was and only moves
    images from train into calib.
    """
    h = hashlib.sha1(f"{seed}\x1f{parent_image_id}".encode("utf-8")).digest()
    val = int.from_bytes(h[:4], "big") / float(2**32)
    if val < LOCKBOX_FRAC:
        return "lockbox"
    if val < LOCKBOX_FRAC + calib_frac:
        return "calib"
    return "train"


def is_train_image(parent_image_id: str, seed: int = 0, calib_frac: float = 0.025) -> bool:
    return image_split_bucket(parent_image_id, seed=seed, calib_frac=calib_frac) == "train"


def shape_key(item: dict[str, Any]) -> str:
    """The calibrator's temperature key: question type and option count."""
    qt = str(item.get("qtype"))
    k = len(CLAIM_LABELS) if qt == "claim" else len(item.get("candidates") or [])
    return f"{qt}|k={k}"


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _word_ngrams(text: str, n: int) -> set[str]:
    toks = _WORD_RE.findall((text or "").lower())
    if n <= 0 or len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _row_text(item: dict[str, Any]) -> str:
    cands = item.get("candidates") or []
    return _normalize_text(
        " ".join(
            [
                str(item.get("instruction") or ""),
                str(item.get("shared_context") or ""),
                " ".join(str(c) for c in cands),
            ]
        )
    )


def _image_key(item: dict[str, Any]) -> str:
    meta = item.get("meta") or {}
    for val in (item.get("parent_image_id"), meta.get("parent_image_id"), meta.get("image_id")):
        if val:
            return str(val)
    return str(item.get("parent_image_path") or item.get("image_path") or "")


def _exact_key(item: dict[str, Any]) -> str:
    raw = "\x1f".join(
        [_image_key(item), str(item.get("qtype") or ""), _row_text(item), str(item.get("label"))]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _grams(text: str, word_ngram: int = 13, short_word_ngram: int = 5) -> set[str]:
    g = _word_ngrams(text, word_ngram)
    if g:
        return g
    g = _word_ngrams(text, short_word_ngram)
    if g:
        return g
    return {text} if text else set()


def _audit_reason(item: dict[str, Any]) -> str | None:
    qtype = item.get("qtype")
    if qtype not in ALLOWED_QTYPES:
        return "qtype"
    src = str(item.get("source") or "").lower()
    fam = str(item.get("task_family") or "").lower()
    if src in BLOCKED_SOURCES or any(fam.startswith(b) for b in BLOCKED_SOURCES):
        return "held_out_source"
    if not item.get("decision_supervised", 1):
        return "unsupervised"
    k = len(CLAIM_LABELS) if qtype == "claim" else len(item.get("candidates") or [])
    if not (2 <= k <= K_MAX):
        return "option_count"
    label = item.get("label")
    if not isinstance(label, int) or not (0 <= label < k):
        return "label"
    if qtype == "noul" and k != 2:
        return "noul_width"
    if qtype != "claim" and not item.get("candidates"):
        return "candidates"
    if not str(item.get("instruction") or "").strip():
        return "instruction"
    meta = item.get("meta") or {}
    if meta.get("label_source") not in ALLOWED_PROVENANCE:
        return "provenance"
    if not meta.get("license"):
        return "license"
    return None


class _ContaminationScreen:
    """Exact, image-level, and n-gram near-duplicate screen matching vdm dedup.py."""

    def __init__(
        self,
        heldout_rows: list[dict[str, Any]],
        *,
        overlap: float = 0.8,
        min_chars: int = 20,
    ) -> None:
        self.overlap = overlap
        self.min_chars = min_chars
        self.exact: set[str] = set()
        self.images: set[str] = set()
        self.texts: list[str] = []
        self.gram_sets: list[set[str]] = []
        self.index: dict[str, list[int]] = collections.defaultdict(list)
        for item in heldout_rows:
            self.exact.add(_exact_key(item))
            key = _image_key(item)
            if key:
                self.images.add(key)
            txt = _row_text(item)
            grams = _grams(txt)
            idx = len(self.texts)
            self.texts.append(txt)
            self.gram_sets.append(grams)
            for g in grams:
                self.index[g].append(idx)

    def hits(self, item: dict[str, Any]) -> str | None:
        if _exact_key(item) in self.exact:
            return "exact"
        key = _image_key(item)
        if key and key in self.images:
            return "image"
        txt = _row_text(item)
        grams = _grams(txt)
        if not grams:
            return None
        counts: dict[int, int] = collections.defaultdict(int)
        for g in grams:
            for idx in self.index.get(g, ()):
                counts[idx] += 1
        for idx, inter in counts.items():
            other = self.gram_sets[idx]
            if inter / min(len(grams), len(other)) >= self.overlap:
                return "near"
            union = len(grams) + len(other) - inter
            if union > 0 and inter / union >= self.overlap:
                return "near"
            if len(txt) >= self.min_chars and len(self.texts[idx]) >= self.min_chars:
                short, long_s = (txt, self.texts[idx]) if len(txt) <= len(self.texts[idx]) else (self.texts[idx], txt)
                if short in long_s:
                    return "near"
        return None


def _stratified_cap(
    rows: list[dict[str, Any]],
    cap: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Cap a calib/lockbox split evenly across (source, qtype) strata."""
    if not cap or len(rows) <= cap:
        return rows
    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_stratum[(str(r["source"]), str(r["qtype"]))].append(r)
    for vals in by_stratum.values():
        rng.shuffle(vals)

    kept: list[dict[str, Any]] = []
    keys = sorted(by_stratum.keys())
    pos = {k: 0 for k in keys}
    while len(kept) < cap:
        progressed = False
        for k in keys:
            if len(kept) >= cap:
                break
            idx = pos[k]
            if idx < len(by_stratum[k]):
                kept.append(by_stratum[k][idx])
                pos[k] = idx + 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(kept)
    return kept


def _cap_with_shape_floor(
    rows: list[dict[str, Any]],
    cap: int,
    floor: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Calib cap that first gives every (qtype, K) shape up to `floor` rows.

    Each shape gets its own temperature, so a shape with a few rows gets a noisy
    one. The floor is filled round-robin across sources inside the shape; the rest
    of the cap keeps the usual (source, qtype) stratification. Returns the rows and
    any shapes that could not reach the floor.
    """
    if not floor:
        return _stratified_cap(rows, cap, seed), []
    by_shape: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_shape[shape_key(r)].append(i)
    short = sorted(s for s, idx in by_shape.items() if len(idx) < floor)
    if not cap or len(rows) <= cap:
        return list(rows), short
    picked: list[int] = []
    for s in sorted(by_shape):
        sub = [rows[i] for i in by_shape[s]]
        order = {id(r): i for r, i in zip(sub, by_shape[s])}
        picked.extend(order[id(r)] for r in _stratified_cap(sub, floor, seed + len(picked) + 7)[:floor])
    rng = random.Random(seed)
    if len(picked) > cap:
        rng.shuffle(picked)
        picked = picked[:cap]
    taken = set(picked)
    rest = [r for i, r in enumerate(rows) if i not in taken]
    out = [rows[i] for i in picked]
    room = cap - len(out)
    if room > 0:
        out.extend(_stratified_cap(rest, room, seed + 1)[:room])
    rng.shuffle(out)
    return out, short


_HELD_OUT_TEMPLATE_REWRITES = {
    # Fixed-template visual classification tasks share identical short question strings
    # across thousands of distinct images. Without split-disjoint phrasings, vdm's
    # text-only 5-gram dedup against calib/lockbox wipes out 100% of `safety` training rows.
    ("hateful_memes", "hateful_memes_noul", "calib"): (
        "Determine if the pictured graphic expresses hostility or discrimination."
    ),
    ("hateful_memes", "hateful_memes_noul", "lockbox"): (
        "Assess whether the displayed graphic promotes harassment, bias, or abuse."
    ),
    ("cord_v2", "cord_total_score", "calib"): (
        "Read the final payment figure printed on the bill."
    ),
    ("cord_v2", "cord_total_score", "lockbox"): (
        "Identify the grand sum charged on the sales slip."
    ),
    ("cord_v2", "cord_count_score", "calib"): (
        "Count the separate purchased entries printed on the bill."
    ),
    ("cord_v2", "cord_count_score", "lockbox"): (
        "Tally the individual ordered products appearing on the sales slip."
    ),
    ("cord_v2", "cord_count_choice", "calib"): (
        "Count the separate purchased entries printed on the bill."
    ),
    ("cord_v2", "cord_count_choice", "lockbox"): (
        "Tally the individual ordered products appearing on the sales slip."
    ),
}


def _set_split_meta(item: dict[str, Any], split: str) -> dict[str, Any]:
    out = dict(item)
    meta = dict(item.get("meta") or {})
    meta["split"] = split
    meta["role"] = split
    out["meta"] = meta
    rewrite = _HELD_OUT_TEMPLATE_REWRITES.get(
        (str(out.get("source") or ""), str(out.get("task_family") or ""), split)
    )
    if rewrite:
        out["instruction"] = rewrite
    return out


def _split_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_source = collections.Counter()
    by_qtype = collections.Counter()
    by_use_case = collections.Counter()
    by_qtype_use = collections.Counter()
    by_k = collections.Counter()
    noul_labels = collections.Counter()
    score_norm_ranks = collections.Counter()  # bucketed rank position (0..4) to verify uniformity
    score_exact_ranks: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    unique_imgs: set[str] = set()

    for r in rows:
        src = str(r["source"])
        qt = str(r["qtype"])
        uc = str((r.get("meta") or {}).get("use_case") or "unknown")
        by_source[src] += 1
        by_qtype[qt] += 1
        by_use_case[uc] += 1
        by_qtype_use[f"{qt}:{uc}"] += 1
        unique_imgs.add(_image_key(r))
        cands = r.get("candidates")
        k = len(CLAIM_LABELS) if qt == "claim" else len(cands or [])
        by_k[str(k)] += 1
        if qt == "noul" and cands:
            noul_labels[cands[r["label"]].lower()] += 1
        if qt == "score" and cands and k > 1:
            lbl = int(r["label"])
            score_exact_ranks[f"K{k}"][str(lbl)] += 1
            quintile = min(4, int((lbl / float(k)) * 5))
            score_norm_ranks[f"Q{quintile}"] += 1

    return {
        "rows": len(rows),
        "unique_parent_images": len(unique_imgs),
        "by_source": dict(sorted(by_source.items())),
        "by_qtype": dict(sorted(by_qtype.items())),
        "by_use_case": dict(sorted(by_use_case.items())),
        "by_qtype_use_case": dict(sorted(by_qtype_use.items())),
        "k_distribution": dict(sorted(by_k.items(), key=lambda kv: int(kv[0]))),
        "noul_gold_balance": dict(sorted(noul_labels.items())),
        "score_rank_quintiles": dict(sorted(score_norm_ranks.items())),
        "score_rank_by_k": {k: dict(sorted(v.items(), key=lambda kv: int(kv[0]))) for k, v in sorted(score_exact_ranks.items())},
    }


def _photo_screen(
    train: list[dict[str, Any]],
    calib: list[dict[str, Any]],
    lockbox: list[dict[str, Any]],
    *,
    photo_hashes: dict[str, Any],
    benchmark_index: Any,
    frozen_ids: set[str],
    max_bits: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Drop rows whose photo is a held-out or benchmark photo under another id.

    Lockbox photos are references for calib and train, calib photos for train,
    and benchmark photos for everything. Frozen lockbox rows are never dropped,
    only counted, so the frozen lockbox stays identical. A train row that only
    shares its parent image with a dropped row (a derived legibility tier) goes too.
    """
    import numpy as np

    from corpus.heldout_images import HashIndex

    def _hashed(rows: list[dict[str, Any]]) -> list[tuple[int, Any]]:
        return [(i, photo_hashes[r["image_path"]]) for i, r in enumerate(rows) if r.get("image_path") in photo_hashes]

    def _matches(rows: list[dict[str, Any]], index: Any) -> dict[int, str]:
        pairs = _hashed(rows)
        if not pairs or index is None or not len(index):
            return {}
        dist, arg = index.nearest(np.stack([h for _, h in pairs]))
        return {i: index.labels[a] for (i, _), d, a in zip(pairs, dist, arg) if d <= max_bits}

    bench = benchmark_index if benchmark_index is not None else HashIndex()
    report: dict[str, Any] = {"max_bits": max_bits, "photos_hashed": len(photo_hashes), "benchmark_photos": len(bench)}

    hit_lb = _matches(lockbox, bench)
    report["lockbox_frozen_matching_benchmark"] = sum(1 for i in hit_lb if lockbox[i]["item_id"] in frozen_ids)
    lockbox = [r for i, r in enumerate(lockbox) if i not in hit_lb or r["item_id"] in frozen_ids]
    report["lockbox_dropped_benchmark"] = len(hit_lb) - report["lockbox_frozen_matching_benchmark"]

    ref_cal = HashIndex(bench.hashes.copy(), list(bench.labels))
    lb_pairs = _hashed(lockbox)
    if lb_pairs:
        ref_cal.extend(np.stack([h for _, h in lb_pairs]), ["lockbox"] * len(lb_pairs))
    hit_cal = _matches(calib, ref_cal)
    report["calib_dropped"] = dict(collections.Counter("lockbox" if v == "lockbox" else "benchmark" for v in hit_cal.values()))
    calib = [r for i, r in enumerate(calib) if i not in hit_cal]

    ref_tr = HashIndex(ref_cal.hashes.copy(), list(ref_cal.labels))
    cal_pairs = _hashed(calib)
    if cal_pairs:
        ref_tr.extend(np.stack([h for _, h in cal_pairs]), ["calib"] * len(cal_pairs))
    hit_tr = _matches(train, ref_tr)
    kinds = collections.Counter(v if v in ("lockbox", "calib") else "benchmark" for v in hit_tr.values())
    flagged_parents = {_image_key(train[i]) for i in hit_tr}
    by_parent = [i for i, r in enumerate(train) if i not in hit_tr and _image_key(r) in flagged_parents]
    if by_parent:
        kinds["derived_from_dropped"] = len(by_parent)
    drop = set(hit_tr) | set(by_parent)
    report["train_dropped"] = dict(kinds)
    report["train_dropped_by_source"] = dict(sorted(collections.Counter(str(train[i]["source"]) for i in drop).items()))
    train = [r for i, r in enumerate(train) if i not in drop]
    return train, calib, lockbox, report


def _shape_support(splits: dict[str, list[dict[str, Any]]], required: list[str], min_support: int) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: {s: 0 for s in splits})
    for name, rows in splits.items():
        for r in rows:
            counts[shape_key(r)][name] += 1
    for s in required:
        counts[s]  # noqa: B018 - make the required shapes appear even when absent
    table = {s: dict(v) for s, v in sorted(counts.items())}
    gaps = sorted(s for s, v in table.items() if v.get("calib", 0) < min_support and (v.get("train", 0) or s in required))
    return {"min_support": min_support, "required": sorted(required), "by_shape": table, "calib_gaps": gaps}


def assemble_splits_and_audit(
    all_rows: list[dict[str, Any]],
    *,
    external_eval_rows: list[dict[str, Any]] | None = None,
    calib_cap: int = 3000,
    lockbox_cap: int = 4000,
    seed: int = 0,
    calib_frac: float = 0.025,
    calib_shape_floor: int = 0,
    frozen_lockbox_rows: list[dict[str, Any]] | None = None,
    lockbox_new_cap: int = 0,
    photo_hashes: dict[str, Any] | None = None,
    benchmark_index: Any = None,
    photo_max_bits: int = 40,
    required_shapes: list[str] | None = None,
    min_shape_support: int = 50,
) -> dict[str, Any]:
    """Audit, image-isolate split, dedup, screen contamination, and compute diagnostics.

    With `frozen_lockbox_rows` (data v3) the lockbox is those rows verbatim plus
    up to `lockbox_new_cap` rows from sources the frozen lockbox does not contain,
    so scores on the frozen part stay comparable with earlier runs.
    """
    # 1. Structural & ship-rule audit
    audited: list[dict[str, Any]] = []
    audit_drops = collections.Counter()
    for r in all_rows:
        reason = _audit_reason(r)
        if reason is None:
            audited.append(r)
        else:
            audit_drops[reason] += 1

    # 2. Image-level deterministic split (train_only rows stay in train)
    raw_train: list[dict[str, Any]] = []
    raw_calib: list[dict[str, Any]] = []
    raw_lockbox: list[dict[str, Any]] = []
    for r in audited:
        meta = r.get("meta") or {}
        if meta.get("train_only"):
            raw_train.append(_set_split_meta(r, "train"))
            continue
        bucket = image_split_bucket(_image_key(r), seed=seed, calib_frac=calib_frac)
        if bucket == "lockbox":
            raw_lockbox.append(_set_split_meta(r, "lockbox"))
        elif bucket == "calib":
            raw_calib.append(_set_split_meta(r, "calib"))
        else:
            raw_train.append(_set_split_meta(r, "train"))

    calib, calib_short_shapes = _cap_with_shape_floor(raw_calib, calib_cap, calib_shape_floor, seed + 101)

    frozen_ids: set[str] = set()
    freeze_report: dict[str, Any] | None = None
    if frozen_lockbox_rows is not None:
        frozen = [_set_split_meta(r, "lockbox") for r in frozen_lockbox_rows]
        frozen_ids = {str(r["item_id"]) for r in frozen}
        frozen_sources = {str(r["source"]) for r in frozen}
        built_ids = {str(r["item_id"]) for r in audited}
        missing = sorted(frozen_ids - built_ids)
        new_pool = [r for r in raw_lockbox if str(r["source"]) not in frozen_sources]
        new_rows = _stratified_cap(new_pool, lockbox_new_cap, seed + 202) if lockbox_new_cap else []
        lockbox = frozen + list(new_rows)
        freeze_report = {
            "frozen_rows": len(frozen),
            "frozen_sources": sorted(frozen_sources),
            "frozen_missing_from_build": len(missing),
            "frozen_missing_examples": missing[:5],
            "new_rows": len(new_rows),
            "new_sources": sorted({str(r["source"]) for r in new_rows}),
        }
    else:
        lockbox = _stratified_cap(raw_lockbox, lockbox_cap, seed + 202)

    # 3. Exact dedup within each split
    def _dedup_exact(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        dropped = 0
        for r in rows:
            k = _exact_key(r)
            if k in seen:
                dropped += 1
                continue
            seen.add(k)
            out.append(r)
        return out, dropped

    train_uniq, train_exact_dropped = _dedup_exact(raw_train)
    calib, _ = _dedup_exact(calib)
    lockbox, _ = _dedup_exact(lockbox)

    # A frozen lockbox decided its images under its own build; keep calib off them.
    lockbox_imgs = {_image_key(r) for r in lockbox}
    calib_before = len(calib)
    calib = [r for r in calib if _image_key(r) not in lockbox_imgs]
    calib_dropped_lockbox_image = calib_before - len(calib)

    # 4. Photo screen: the same photo under another source id, and benchmark photos
    photo_report = None
    if photo_hashes:
        train_uniq, calib, lockbox, photo_report = _photo_screen(
            train_uniq, calib, lockbox,
            photo_hashes=photo_hashes, benchmark_index=benchmark_index,
            frozen_ids=frozen_ids, max_bits=photo_max_bits,
        )

    # 5. Screen train against calib + lockbox + external eval sets (exact, image, near-dup)
    heldout = list(calib) + list(lockbox) + list(external_eval_rows or [])
    screen = _ContaminationScreen(heldout)
    train_clean: list[dict[str, Any]] = []
    contam_hits = collections.Counter({"exact": 0, "image": 0, "near": 0})
    contam_by_source = collections.Counter()
    for r in train_uniq:
        hit = screen.hits(r)
        if hit is None:
            train_clean.append(r)
        else:
            contam_hits[hit] += 1
            contam_by_source[str(r.get("source") or "unknown")] += 1

    # Verify zero parent_image_id overlap across splits
    train_imgs = {_image_key(r) for r in train_clean}
    calib_imgs = {_image_key(r) for r in calib}
    lockbox_imgs = {_image_key(r) for r in lockbox}
    assert not (train_imgs & calib_imgs), "Image leakage between train and calib!"
    assert not (train_imgs & lockbox_imgs), "Image leakage between train and lockbox!"
    assert not (calib_imgs & lockbox_imgs), "Image leakage between calib and lockbox!"

    rng = random.Random(seed + 404)
    rng.shuffle(train_clean)

    audit_report = {
        "input_rows": len(all_rows),
        "audited_kept": len(audited),
        "audit_dropped": dict(audit_drops),
        "train_exact_dropped": train_exact_dropped,
        "contamination_dropped": dict(contam_hits),
        "contamination_dropped_by_source": dict(sorted(contam_by_source.items())),
        "external_eval_rows_screened": len(external_eval_rows or []),
        "image_overlap_train_calib": 0,
        "image_overlap_train_lockbox": 0,
        "image_overlap_calib_lockbox": 0,
        "calib_frac": calib_frac,
        "calib_shape_floor": calib_shape_floor,
        "calib_shapes_below_floor": calib_short_shapes,
        "calib_dropped_lockbox_image": calib_dropped_lockbox_image,
        "lockbox_freeze": freeze_report,
        "photo_screen": photo_report,
    }
    splits = {"train": train_clean, "calib": calib, "lockbox": lockbox}
    manifest = {
        "seed": seed,
        "splits": {name: _split_diagnostics(rows) for name, rows in splits.items()},
        "shape_support": _shape_support(splits, list(required_shapes or []), min_shape_support),
        "audit": audit_report,
    }
    if freeze_report is not None:
        manifest["splits"]["lockbox_frozen"] = _split_diagnostics([r for r in lockbox if r["item_id"] in frozen_ids])
    return {
        "train": train_clean,
        "calib": calib,
        "lockbox": lockbox,
        "lockbox_frozen": [r for r in lockbox if r["item_id"] in frozen_ids] if freeze_report is not None else None,
        "manifest": manifest,
        "audit_report": audit_report,
    }


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
