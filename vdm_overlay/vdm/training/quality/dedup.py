# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Exact and near-duplicate removal against held-out evaluation and the lockbox.

Near-duplicate follows the published H2O screen: a row is removed when it
shares at least 80% of its word 13-grams with an evaluation row (overlap
coefficient), or when the Jaccard of those n-grams is at least 0.8. Short
questions, which have no 13-gram, use word 5-grams and then a normalized
substring check. The same screen runs against the lockbox. Training rows are
also exact-deduped against each other.

Image-level isolation from the paper is part of the same pass: a training row
whose parent image appears in an evaluation or lockbox row is removed even
when the question text is different.
"""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from vdm.training.quality.audit import image_key

_WORD = re.compile(r"[a-z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(_WORD.findall((text or "").lower()))


def word_ngrams(text: str, n: int) -> set[str]:
    tokens = _WORD.findall((text or "").lower())
    if n <= 0 or len(tokens) < n:
        return set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def row_text(item: dict) -> str:
    cands = item.get("candidates") or []
    cand_text = " ".join(str(c) for c in cands)
    return normalize_text(
        " ".join(
            [
                str(item.get("instruction") or ""),
                str(item.get("shared_context") or ""),
                cand_text,
            ]
        )
    )


def exact_key(item: dict) -> str:
    raw = "\x1f".join(
        [
            image_key(item),
            str(item.get("qtype") or ""),
            row_text(item),
            str(item.get("label")),
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _grams_for(text: str, rules: dict) -> set[str]:
    n = int(rules.get("word_ngram", 13))
    grams = word_ngrams(text, n)
    if grams:
        return grams
    short = int(rules.get("short_word_ngram", 5))
    grams = word_ngrams(text, short)
    if grams:
        return grams
    if text:
        return {text}
    return set()


def _substring_hit(a: str, b: str, min_chars: int) -> bool:
    if len(a) < min_chars or len(b) < min_chars:
        return False
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return short in long


def _near_counts(a: set[str], b: set[str], inter: int, threshold: float) -> bool:
    """``inter`` must already be ``|a ∩ b|``."""
    if inter == 0 or not a or not b:
        return False
    if inter / min(len(a), len(b)) >= threshold:
        return True
    union = len(a) + len(b) - inter
    return union > 0 and inter / union >= threshold


class _Screen:
    def __init__(self, rows: list[dict], rules: dict):
        self.threshold = float(rules.get("near_dup_overlap", 0.8))
        self.min_chars = int(rules.get("min_substring_chars", 20))
        self.rules = rules
        self.exact: set[str] = set()
        self.images: set[str] = set()
        self.texts: list[str] = []
        self.gram_sets: list[set[str]] = []
        self.index: dict[str, list[int]] = defaultdict(list)
        for item in rows:
            self._add(item)

    def _add(self, item: dict) -> None:
        self.exact.add(exact_key(item))
        key = image_key(item)
        if key:
            self.images.add(key)
        text = row_text(item)
        grams = _grams_for(text, self.rules)
        idx = len(self.texts)
        self.texts.append(text)
        self.gram_sets.append(grams)
        for gram in grams:
            self.index[gram].append(idx)

    def hits(self, item: dict) -> str | None:
        if exact_key(item) in self.exact:
            return "exact"
        key = image_key(item)
        if key and key in self.images:
            return "image"
        text = row_text(item)
        grams = _grams_for(text, self.rules)
        if not grams:
            return None
        hits: dict[int, int] = defaultdict(int)
        for gram in grams:
            for idx in self.index.get(gram, ()):
                hits[idx] += 1
        for idx, inter in hits.items():
            other = self.gram_sets[idx]
            if _near_counts(grams, other, inter, self.threshold):
                return "near"
            if _substring_hit(text, self.texts[idx], self.min_chars):
                return "near"
        return None


def dedup_items(
    train: list[dict],
    eval_rows: list[dict],
    lockbox_rows: list[dict],
    rules: dict,
) -> tuple[list[dict], dict]:
    """Drop train-train exact duplicates, then anything that hits eval or lockbox."""
    seen: set[str] = set()
    unique: list[dict] = []
    train_exact = 0
    for item in train:
        key = exact_key(item)
        if key in seen:
            train_exact += 1
            continue
        seen.add(key)
        unique.append(item)

    screen = _Screen(list(eval_rows) + list(lockbox_rows), rules)
    kept: list[dict] = []
    hits = {"exact": 0, "near": 0, "image": 0}
    for item in unique:
        reason = screen.hits(item)
        if reason is None:
            kept.append(item)
        else:
            hits[reason] = hits.get(reason, 0) + 1
    report = {
        "train_exact_dropped": train_exact,
        "contamination": hits,
        "contamination_dropped": sum(hits.values()),
        "kept": len(kept),
        "in": len(train),
    }
    return kept, report
